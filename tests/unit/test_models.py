import asyncio
import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import BaseModel, ConfigDict

from autograder2.config import Config, Lock, Models, pin, read_lock
from autograder2.llm.client import FatalError, Gateway
from autograder2.llm.models import (
    Catalog,
    ModelError,
    ModelInfo,
    check,
    fetch_catalog,
    recheck_providers,
)
from autograder2.workspace import Workspace


def model(
    slug: str,
    inputs: tuple[str, ...] = ("text", "image"),
    params: tuple[str, ...] = ("max_tokens", "structured_outputs"),
    alias_of: str | None = None,
) -> dict[str, Any]:
    """An entry of the models API, as `GET /api/v1/models` lists it."""
    entry: dict[str, Any] = {
        "id": slug,
        "canonical_slug": f"{slug}-20261001",
        "architecture": {"input_modalities": list(inputs)},
        "supported_parameters": list(params),
        "pricing": {"prompt": "0.000001", "completion": "0.000002"},
    }
    if alias_of:
        entry["alias_target"] = {"name": "Vendor: Vision", "slug": alias_of}
    return entry


def endpoint(
    slug: str,
    tag: str,
    safety_retention: bool | None = False,
    params: tuple[str, ...] = ("max_tokens", "structured_outputs"),
) -> dict[str, Any]:
    """An entry of `GET /api/v1/endpoints/zdr`."""
    return {
        "model_id": slug,
        "tag": tag,
        "safety_retention": safety_retention,
        "supported_parameters": list(params),
    }


def without(key: str, entry: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in entry.items() if k != key}


MODELS = [
    model("~vendor/vision-latest", alias_of="vendor/vision-2"),
    model("vendor/vision-2"),
    model("vendor/text-1", inputs=("text",)),
    model("vendor/loose-1", params=("max_tokens",)),
    model("vendor/kept-1"),
    model("vendor/null-1"),
    model("vendor/unflagged-1"),
]
# The provider "retainer" also serves vendor/vision-2. It keeps data, so it is not
# in the ZDR list at all.
ZDR_ENDPOINTS = [
    endpoint("vendor/vision-2", "zero"),
    endpoint("vendor/vision-2", "safety", safety_retention=True),
    endpoint("vendor/vision-2", "cloud"),  # in `only` it would also allow cloud/eu
    endpoint("vendor/vision-2", "cloud/eu", safety_retention=True),
    endpoint("vendor/vision-2", "nojson", params=("max_tokens",)),
    endpoint("vendor/text-1", "zero"),
    endpoint("vendor/loose-1", "zero"),
    endpoint("vendor/kept-1", "safety", safety_retention=True),
    # Anything but an explicit false may retain: a null flag, or none at all.
    endpoint("vendor/null-1", "zero", safety_retention=None),
    without("safety_retention", endpoint("vendor/unflagged-1", "zero")),
    # An entry with no tag cannot be named in `only`, so it is skipped.
    without("tag", endpoint("vendor/vision-2", "zero")),
]


class OpenRouter:
    """Lists MODELS and `zdr` (a list, a reply, or an error to raise), and answers
    a completion with each reply in turn, the last repeating, served by
    `served_by` or the model asked for."""

    def __init__(
        self,
        *replies: str,
        served_by: str | None = None,
        zdr: list[dict[str, Any]] | httpx.Response | Exception = ZDR_ENDPOINTS,
    ) -> None:
        self.replies = list(replies) or ['{"letter": "B"}']
        self.served_by = served_by
        self.zdr = zdr
        self.paths: list[str] = []
        self.completions: list[dict[str, Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.paths.append(request.url.path)
        if request.url.path == "/api/v1/models":
            return httpx.Response(200, json={"data": MODELS})
        if request.url.path == "/api/v1/endpoints/zdr":
            if isinstance(self.zdr, Exception):
                raise self.zdr
            if isinstance(self.zdr, httpx.Response):
                return self.zdr
            return httpx.Response(200, json={"data": self.zdr})
        body = json.loads(request.content)
        self.completions.append(body)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return httpx.Response(
            200,
            json={
                "model": self.served_by or body["model"],
                "choices": [{"message": {"content": reply}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "cost": 0.0001},
            },
        )


def catalog() -> Catalog:
    transport = httpx.MockTransport(OpenRouter())
    return asyncio.run(fetch_catalog("test-key", transport=transport))


def resolve(name: str, *, strict_privacy: bool = True) -> ModelInfo:
    return catalog().resolve(name, strict_privacy=strict_privacy)


def test_an_alias_resolves_to_its_concrete_model() -> None:
    assert resolve("~vendor/vision-latest", strict_privacy=False) == ModelInfo(
        slug="vendor/vision-2",  # the models API `id`, not the dated canonical_slug
        supported_parameters=frozenset({"max_tokens", "structured_outputs"}),
        accepts_images=True,
        prompt_price=Decimal("0.000001"),
        completion_price=Decimal("0.000002"),
    )


def test_only_endpoints_that_retain_nothing_are_pinned() -> None:
    assert resolve("~vendor/vision-latest").providers == {"zero"}


def family(*members: tuple[str, int, dict[str, Any]]) -> Catalog:
    """`~v/m-pro-latest`, which names the first of `members` (slug, created, and any
    other fields), each with an endpoint that retains nothing unless named "kept"."""
    entries = [model("~v/m-pro-latest", alias_of=members[0][0])]
    entries += [model(slug) | {"created": at} | more for slug, at, more in members]
    return Catalog(
        {e["id"]: e for e in entries},
        [endpoint(slug, "zero") for slug, _, more in members if "kept" not in more],
    )


KEPT: dict[str, Any] = {"kept": True}
TEXT_ONLY = {"architecture": {"input_modalities": ["text"]}}


@pytest.mark.parametrize(
    ("members", "strict", "slug"),
    [
        ([("v/m-3-pro", 3, KEPT), ("v/m-2.1-pro", 2, {})], True, "v/m-2.1-pro"),
        (
            [("v/m-3-pro", 3, KEPT), ("v/m-1-pro", 1, {}), ("v/m-2-pro", 2, {})],
            True,
            "v/m-2-pro",
        ),
        ([("v/m-3-pro", 3, {}), ("v/m-2-pro", 2, {})], True, "v/m-3-pro"),
        ([("v/m-3-pro", 3, KEPT), ("v/m-2-pro", 2, {})], False, "v/m-3-pro"),
        ([("v/m-3-pro", 3, KEPT), ("v/m-2-mini", 2, {})], True, "v/m-3-pro"),
        ([("v/m-3-pro", 3, KEPT), ("v/m-2-pro:batch", 2, {})], True, "v/m-3-pro"),
        ([("v/m-3-pro", 3, KEPT), ("v/m-2-pro", 2, TEXT_ONLY)], True, "v/m-3-pro"),
        ([("v/m-3-pro", 3, KEPT), ("v/m-2-pro", 2, KEPT)], True, "v/m-3-pro"),
    ],
    ids=[
        "the one before it",
        "the newest that passes",
        "the latest passes",
        "privacy relaxed",
        "another family",
        "a batch variant",
        "one that takes no image",
        "none passes",
    ],
)
def test_an_alias_is_the_newest_of_its_family_that_retains_nothing(
    members: list[tuple[str, int, dict[str, Any]]], strict: bool, slug: str
) -> None:
    found = family(*members).resolve("~v/m-pro-latest", strict_privacy=strict)

    assert found.slug == slug


def test_a_concrete_slug_is_never_replaced_by_another_of_its_family() -> None:
    catalog = family(("v/m-3-pro", 3, KEPT), ("v/m-2-pro", 2, {}))

    assert catalog.resolve("v/m-3-pro", strict_privacy=True).slug == "v/m-3-pro"
    assert check(catalog, {"solver": "v/m-3-pro"}, strict_privacy=True) == {
        "solver": [
            "solver: v/m-3-pro has no endpoint that retains nothing (zero data"
            " retention without Safety Retention) and accepts a JSON schema, and"
            " strict_privacy is on"
        ]
    }


@pytest.mark.parametrize("slug", ["vendor/null-1", "vendor/unflagged-1"])
def test_a_null_or_missing_retention_flag_counts_as_retaining(slug: str) -> None:
    assert resolve(slug).providers == frozenset()


def test_relaxed_privacy_pins_no_providers_and_needs_none() -> None:
    assert resolve("vendor/kept-1", strict_privacy=False).providers == frozenset()
    assert check(catalog(), {"reader": "vendor/kept-1"}, strict_privacy=False) == {
        "reader": []
    }


@pytest.mark.parametrize(
    ("role", "name", "problem"),
    [
        ("solver", "~vendor/vision-latest", None),
        (
            "reader",
            "vendor/text-1",
            "reader: vendor/text-1 does not accept image input",
        ),
        (
            "grader",
            "vendor/loose-1",
            "grader: vendor/loose-1 does not support structured outputs",
        ),
        (
            "mapper",
            "vendor/kept-1",
            "mapper: vendor/kept-1 has no endpoint that retains nothing (zero data"
            " retention without Safety Retention) and accepts a JSON schema, and"
            " strict_privacy is on",
        ),
        (
            "parser",
            "~vendor/gone-latest",
            "parser: OpenRouter lists no concrete model for ~vendor/gone-latest",
        ),
    ],
    ids=["passes", "text only", "no structured outputs", "retains", "unknown"],
)
def test_check_names_the_role_the_model_and_the_reason(
    role: str, name: str, problem: str | None
) -> None:
    assert check(catalog(), {role: name}, strict_privacy=True) == {
        role: [problem] if problem else []
    }


class Letter(BaseModel):
    model_config = ConfigDict(extra="forbid")

    letter: str


def ask(gateway: Gateway, model: ModelInfo) -> Any:
    return gateway.call("reader", model, "system", [], ["item"], Letter, "v1")


def test_every_request_goes_only_to_the_pinned_providers(tmp_path: Path) -> None:
    pinned = resolve("~vendor/vision-latest")
    server = OpenRouter("{}", '{"letter": "B"}')  # the first needs the repair

    async def main() -> None:
        transport = httpx.MockTransport(server)
        async with Gateway(tmp_path / "c.sqlite", "k", transport=transport) as gateway:
            await ask(gateway, pinned)

    asyncio.run(main())

    assert [body["provider"] for body in server.completions] == 2 * [
        {
            "require_parameters": True,
            "data_collection": "deny",
            "zdr": True,
            "only": ["zero"],
        }
    ]


def test_a_response_from_another_slug_than_the_pinned_one_raises(
    tmp_path: Path,
) -> None:
    pinned = resolve("~vendor/vision-latest")
    server = OpenRouter(served_by="vendor/vision-3")

    async def main() -> None:
        transport = httpx.MockTransport(server)
        async with Gateway(tmp_path / "c.sqlite", "k", transport=transport) as gateway:
            await ask(gateway, pinned)

    with pytest.raises(FatalError, match="asked for vendor/vision-2, served by"):
        asyncio.run(main())


def config_with(**roles: str) -> Config:
    names = dict.fromkeys(Models.model_fields, "~vendor/vision-latest")
    return Config(models=Models(**names | roles), strict_privacy=True)


def test_pin_writes_a_lock_that_is_then_read_back_as_it_is(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path / "ws")
    server = OpenRouter()

    lock = asyncio.run(
        pin(workspace, config_with(), "k", transport=httpx.MockTransport(server))
    )
    untouched = OpenRouter()
    again = asyncio.run(
        pin(
            workspace,
            config_with(reader="vendor/text-1"),
            "k",
            transport=httpx.MockTransport(untouched),
        )
    )

    assert lock.profile == "balanced"
    assert set(lock.models) == set(Models.model_fields)
    assert lock.models["reader"] == resolve("~vendor/vision-latest")
    assert read_lock(workspace.config_lock_toml) == lock
    assert again == lock
    assert untouched.paths == []


NO_CATALOG = (
    "OpenRouter's list of models could not be fetched ({}). Check the network"
    " connection and run the same command again."
)


@pytest.mark.parametrize(
    ("answer", "error"),
    [
        (httpx.ConnectError("connection refused"), "ConnectError"),
        (httpx.Response(200, text="<html>"), "JSONDecodeError"),
        (httpx.Response(200, json={"models": []}), "KeyError"),
        (httpx.Response(200, json={"data": [["a list"]]}), "TypeError"),
    ],
    ids=["no network", "not JSON", "no data", "data of another shape"],
)
def test_a_catalog_that_cannot_be_fetched_is_a_model_error(
    answer: httpx.Response | Exception, error: str
) -> None:
    def models(request: httpx.Request) -> httpx.Response:
        if isinstance(answer, Exception):
            raise answer
        return answer

    with pytest.raises(ModelError) as raised:
        asyncio.run(fetch_catalog("k", transport=httpx.MockTransport(models)))

    assert str(raised.value) == NO_CATALOG.format(error)


def test_pin_refuses_a_model_that_fails_the_check(tmp_path: Path) -> None:
    workspace = Workspace(tmp_path / "ws")
    transport = httpx.MockTransport(OpenRouter())

    with pytest.raises(ModelError, match="reader: vendor/text-1 does not accept"):
        asyncio.run(
            pin(
                workspace, config_with(reader="vendor/text-1"), "k", transport=transport
            )
        )
    assert not workspace.config_lock_toml.exists()


def pinned(tmp_path: Path, *, strict_privacy: bool = True) -> tuple[Path, Lock]:
    """A lock written by `pin` for every role on ~vendor/vision-latest."""
    workspace = Workspace(tmp_path / "ws")
    config = config_with().model_copy(update={"strict_privacy": strict_privacy})
    transport = httpx.MockTransport(OpenRouter())
    asyncio.run(pin(workspace, config, "k", transport=transport))
    return workspace.config_lock_toml, read_lock(workspace.config_lock_toml)


def recheck(lock: Lock, server: OpenRouter, *, strict_privacy: bool = True) -> Any:
    transport = httpx.MockTransport(server)
    return asyncio.run(
        recheck_providers(
            lock.models, "k", strict_privacy=strict_privacy, transport=transport
        )
    )


@pytest.mark.parametrize(
    ("zdr", "problem"),
    [
        (ZDR_ENDPOINTS, None),
        (
            [*ZDR_ENDPOINTS, endpoint("vendor/vision-2", "zero/eu", None)],
            "vendor/vision-2 pinned endpoint zero now admits zero/eu, which may"
            " retain data",
        ),
        (
            [e for e in ZDR_ENDPOINTS if e.get("tag") != "zero"],
            "vendor/vision-2 pinned endpoint zero is no longer zero data retention",
        ),
        (
            httpx.Response(500, json={"error": {"code": 500}}),
            "cannot verify the endpoints of vendor/vision-2"
            " (OpenRouter /endpoints/zdr: HTTP 500)",
        ),
        (
            httpx.ConnectError("connection refused"),
            "cannot verify the endpoints of vendor/vision-2 (connection refused)",
        ),
    ],
    ids=["unchanged", "retaining below", "left the list", "HTTP error", "no network"],
)
def test_recheck_finds_pinned_endpoints_that_may_now_retain(
    tmp_path: Path, zdr: Any, problem: str | None
) -> None:
    path, lock = pinned(tmp_path)
    before = path.read_bytes()
    server = OpenRouter(zdr=zdr)

    problems = recheck(lock, server)

    expected = {role: [f"{role}: {problem}"] if problem else [] for role in lock.models}
    assert problems == expected
    assert server.paths == ["/api/v1/endpoints/zdr"]
    assert path.read_bytes() == before


def test_recheck_without_strict_privacy_makes_no_request(tmp_path: Path) -> None:
    path, lock = pinned(tmp_path)
    before = path.read_bytes()
    server = OpenRouter()

    problems = recheck(lock, server, strict_privacy=False)

    assert problems == dict.fromkeys(lock.models, [])
    assert server.paths == []
    assert path.read_bytes() == before


def test_recheck_refuses_a_lock_pinned_without_strict_privacy(tmp_path: Path) -> None:
    _, lock = pinned(tmp_path, strict_privacy=False)

    problems = recheck(lock, OpenRouter())

    assert problems["reader"] == [
        "reader: vendor/vision-2 pinned endpoints: none, so nothing is sent"
    ]
