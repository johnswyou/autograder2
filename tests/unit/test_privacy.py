"""A whole run of the quiz class (tests/fixtures/masking) from a mock OpenRouter, once
with names masked and once without: `prepare` from the blank, `grade` with the
second read, the second grade and the class audit, `regrade` after a criterion is
edited, and `key verify`.

No request holds a student's name as printed, a file name or a student key, in its
URL, its headers or its body, session id included. Every chat request goes to its
role's pinned model on exactly that model's pinned endpoints, with data collection
denied and zero data retention required. With names masked, every image of a
student's page sent after the map is the unmasked run's image with the names
blanked in flat black and nothing else changed.

The mock's answers write the class's names wherever a model's text goes into a
later request: a block's description into the resolve request, a transcript line
into the grade, the second grade and the class audit, a rationale into the audit,
and an invalid read and audit answer into the gateway's repair turn. Each is posted
as `NAME` and stored as written."""

import base64
import functools
import io
import json
import re
import shutil
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image, ImageChops
from typer.testing import CliRunner

from autograder2.cli import app
from autograder2.config import Lock, read_lock, write_lock
from autograder2.grade.ingest import IngestSummary
from autograder2.llm.client import NAME as TOKEN
from autograder2.llm.client import Gateway
from autograder2.llm.models import ModelInfo, recheck_providers
from autograder2.prepare.key import load_key, save_key
from autograder2.workspace import Workspace, read_model
from tests.fixture_truth import QUIZ, QUIZ_SUBMISSIONS, truth_of
from tests.grader import grades
from tests.pinned import (
    CHECKER,
    GRADER,
    MAPPER,
    PARSER,
    READER,
    REFEREE,
    SECOND,
    SOLVER,
    ZDR,
)

MODELS = {
    "parser": PARSER,
    "solver": SOLVER,
    "checker": CHECKER,
    "mapper": MAPPER,
    "reader": READER,
    "grader": GRADER,
    "second": SECOND,
    "referee": REFEREE,
}
# The roles that ask for each response model. A request goes to one of their models.
ASKED_BY = {
    "PageParse": ("parser",),
    "Spec": ("parser",),
    "Solution": ("solver", "checker"),
    "Rulings": ("referee",),
    "Rubric": ("solver",),
    "Grades": ("grader",),
    "Decisions": ("grader",),
    "Inventory": ("mapper",),
    "NamedInventory": ("mapper",),
    "Resolution": ("mapper",),
    "Readings": ("reader", "second"),
}
BLOCK = [0.05, 0.05, 0.95, 0.5]  # the one block of work the mock finds on a page
NAME = [0.6, 0.01, 0.9, 0.04]  # and the name it finds there, clear of the block
IMAGE = re.compile(rb"data:image/[a-z]+;base64,[A-Za-z0-9+/=]+")
# The names the mock's answers write: a student can write a classmate's.
CLASS = [truth_of(pdf).student_name for pdf in QUIZ_SUBMISSIONS]
FIRST, LAST = CLASS[1].split()
WRITTEN = {
    "description": f"a typed name, {CLASS[0]}",
    "line": f"{LAST}, {FIRST}",
    "part": CLASS[2].upper(),
    "rationale": f"Not set up, says {CLASS[0]}.",
    "awarded": f"{FIRST}\n{LAST}",
}


class OpenRouter:
    """Answers every request of a whole run and keeps them all. The checker solves
    a numeric part differently from the solver, so that the referee is asked; the
    first grade request of a problem earns every criterion and later ones lose the
    first, so that the class audit is asked (the self-test's requests, which carry
    no image, earn every criterion); the reader is unsure of every part and
    the second reader is not. Each first answer of a reader and of the audit is
    invalid, so that the gateway repairs it."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.given: list[tuple[str, frozenset[str]]] = []  # each gateway's names
        self.graded: dict[bytes, dict[str, Any]] = {}  # a grade request asked again
        self.first: set[str] = set()  # the problems a grade request was answered for

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path.endswith("/endpoints/zdr"):
            return httpx.Response(200, json={"data": ZDR})
        body = json.loads(request.content)
        texts = [
            json.loads(c["text"])
            for c in body["messages"][1]["content"]
            if c["type"] == "text" and c["text"].startswith(("{", "["))
        ]
        answer = getattr(self, kind(body))(body, texts)
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "choices": [
                    {
                        "message": {"role": "assistant", "content": json.dumps(answer)},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0},
            },
        )

    def PageParse(self, body: Any, texts: list[Any]) -> Any:  # noqa: N802
        return {"items": [], "shared_stems": []}

    def Spec(self, body: Any, texts: list[Any]) -> Any:  # noqa: N802
        return json.loads((QUIZ / "spec.json").read_text())

    def Solution(self, body: Any, texts: list[Any]) -> Any:  # noqa: N802
        value = 2.0 if body["model"] == CHECKER.slug else 1.0
        solved: list[dict[str, Any]] = []
        for part in texts[0]["parts"]:
            answer: dict[str, Any] = dict.fromkeys(("value", "unit", "rel_tol"))
            answer |= {"expression": None, "choices": [], "accept_also": []}
            answer |= {"elements": [], "must_include": []}
            if part["options"]:
                answer["choices"] = part["options"][:1]
            else:
                answer["value"] = value
            solved.append(
                {
                    "part_id": part["id"],
                    "solution": "Work.",
                    "answer": answer,
                    "computation": "" if part["options"] else str(value),
                    "uses": [],
                    "alternatives": [],
                }
            )
        return {"parts": solved}

    def Rulings(self, body: Any, texts: list[Any]) -> Any:  # noqa: N802
        parts = [p for t in texts for p in t.get("parts", []) if "A" in p]
        return {
            "rulings": [
                {"part_id": p["id"], "reason": "A.", "ruling": "A"} for p in parts
            ]
        }

    def Rubric(self, body: Any, texts: list[Any]) -> Any:  # noqa: N802
        criteria = [
            {"kind": "method", "requirement": "Sets it up.", "partial": []},
            {"kind": "final_answer", "requirement": "Right.", "partial": []},
        ]
        return {
            "parts": [
                {"part_id": p["id"], "criteria": criteria, "common_errors": []}
                for p in texts[0]["parts"]
            ]
        }

    def Grades(self, body: Any, texts: list[Any]) -> Any:  # noqa: N802
        if (asked := request_text(body)) in self.graded:  # the second grade
            return self.graded[asked]
        problem = ",".join(t["grade"]["part_id"] for t in texts if "grade" in t)
        loses = problem in self.first
        if b"image_url" in asked:  # a student's work, not the self-test's
            self.first.add(problem)

        def lose(reading: dict[str, Any], criterion: dict[str, Any]) -> str | None:
            lost = loses and criterion["id"].endswith("c1")
            return WRITTEN["rationale"] if lost else None

        found = grades(body, lose).model_dump(mode="json")
        self.graded[asked] = found
        return found

    def Decisions(self, body: Any, texts: list[Any]) -> Any:  # noqa: N802
        [cases] = [t["cases"] for t in texts if "cases" in t]
        awarded = WRITTEN["awarded"] if first_ask(body) else 1
        return {
            "decisions": [
                {"case": c["case"], "reason": "r", "awarded": awarded} for c in cases
            ]
        }

    def Inventory(self, body: Any, texts: list[Any]) -> Any:  # noqa: N802
        description = WRITTEN["description"]
        block = {"box": BLOCK, "label": "", "description": description}
        block["candidates"] = []
        return {"rotation": 0, "photo": False, "blocks": [block]}

    def NamedInventory(self, body: Any, texts: list[Any]) -> Any:  # noqa: N802
        return self.Inventory(body, texts) | {"names": [NAME]}

    def Resolution(self, body: Any, texts: list[Any]) -> Any:  # noqa: N802
        parts, blocks = texts[0]["parts"], texts[1]["blocks"]
        mine = {
            p["id"]: [b for b in blocks if b["page"] == p["home_page"]] for p in parts
        }
        entries = [
            {
                "part_id": id,
                "block_id": found[0]["id"],
                "basis": "position",
                "role": "work",
                "confidence": "high",
            }
            for id, found in mine.items()
            if found
        ]
        claimed = {e["block_id"] for e in entries}
        return {
            "entries": entries,
            "unanswered": [id for id, found in mine.items() if not found],
            "set_aside": [
                {"block_id": b["id"], "reason": "other"}
                for b in blocks
                if b["id"] not in claimed
            ],
        }

    def Readings(self, body: Any, texts: list[Any]) -> Any:  # noqa: N802
        unsure = body["model"] != SECOND.slug
        ids = [p["id"] for p in texts[0]["parts"]]
        options = {p["id"]: p["options"][:1] for p in texts[0]["parts"]}
        return {
            "readings": [
                {
                    "part_id": id,
                    "status": "answered",
                    "medium": "handwritten",
                    "lines": ["x = 4", WRITTEN["line"]],
                    "final_answer": {
                        "choices": options.get(id, []),
                        "value": None,
                        "unit": None,
                        "expression": None,
                    },
                    "elements": [],
                    "uncertain": [1] if unsure else [],
                    "addressed_to_grader": [],
                    "legibility": "clear",
                }
                for id in [*ids, *([WRITTEN["part"]] if first_ask(body) else [])]
            ]
        }

    @property
    def chats(self) -> list[dict[str, Any]]:
        return [
            json.loads(r.content)
            for r in self.requests
            if r.url.path.endswith("/chat/completions")
        ]


def kind(body: dict[str, Any]) -> str:
    """The response model a chat request asks for."""
    return body["response_format"]["json_schema"]["name"]


def request_text(body: dict[str, Any]) -> bytes:
    """A request's messages, images included: what makes it the same request."""
    return json.dumps(body["messages"]).encode()


def first_ask(body: dict[str, Any]) -> bool:
    """Whether a chat request is as its stage built it, not the gateway's repair."""
    return len(body["messages"]) == 2


def run_class(root: Path, masked: bool) -> tuple[OpenRouter, Workspace]:
    """The whole run in `root`, through the command line, each command seen to
    succeed; each gateway's names kept under its command."""
    router = OpenRouter()
    transport = httpx.MockTransport(router)
    command = ""

    def gateway(*args: Any, **options: Any) -> Gateway:
        router.given.append((command, frozenset(options.get("names", ()))))
        return Gateway(*args, transport=transport, requests_per_second=1e6, **options)

    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(root)
        patch.setenv("OPENROUTER_API_KEY", "test-key")
        for where in ("autograder2.cli.Gateway", "autograder2.orchestrator.Gateway"):
            patch.setattr(where, gateway)
        patch.setattr(
            "autograder2.orchestrator.recheck_providers",
            functools.partial(recheck_providers, transport=transport),
        )
        settings = f"strict_privacy = true\nmask_names = {str(masked).lower()}\n"
        Path("autograder2.toml").write_text(settings)
        (root / "blank.pdf").write_bytes((QUIZ / "blank.pdf").read_bytes())
        (root / "subs").mkdir()
        for pdf in QUIZ_SUBMISSIONS:
            (root / "subs" / pdf.name).write_bytes(pdf.read_bytes())
        workspace = Workspace(Path("ws"))
        write_lock(workspace.config_lock_toml, Lock(profile="balanced", models=MODELS))
        on = ["--workspace", "ws"]
        for args in (["prepare", "blank.pdf", *on], ["grade", "subs", *on]):
            command = args[0]
            done = CliRunner().invoke(app, args)
            assert done.exit_code == 0, done.output
        key = load_key(workspace.key_yaml)
        [q2] = [p for p in key.parts if p.id == "Q2"]
        edited = q2.criteria[0].model_copy(update={"requirement": "Edited."})
        q2 = q2.model_copy(update={"criteria": [edited, *q2.criteria[1:]]})
        save_key(
            workspace.key_yaml,
            key.model_copy(
                update={"parts": [q2 if p.id == "Q2" else p for p in key.parts]}
            ),
        )
        for args in (["regrade", *on], ["key", "verify", *on]):
            command = " ".join(args[:-2])
            done = CliRunner().invoke(app, args)
            assert done.exit_code == 0, done.output
        assert not workspace.run_log.exists()
    return router, Workspace(root / "ws")


@pytest.fixture(scope="module")
def runs(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[bool, tuple[OpenRouter, Workspace]]:
    """The whole run, without names masked (False) and with them (True)."""
    return {
        m: run_class(tmp_path_factory.mktemp(f"masked-{m}"), m) for m in (False, True)
    }


def model_of(body: dict[str, Any]) -> ModelInfo:
    """The pinned model of the role a chat request is made for."""
    [model] = {
        MODELS[role].slug: MODELS[role]
        for role in ASKED_BY[kind(body)]
        if MODELS[role].slug == body["model"]
    }.values()
    return model


@pytest.mark.parametrize("masked", [False, True], ids=["off", "on"])
def test_every_request_of_a_whole_run_goes_only_to_its_role_s_endpoints_keeping_nothing(
    runs: dict[bool, tuple[OpenRouter, Workspace]], masked: bool
) -> None:
    router, _ = runs[masked]

    chats = router.chats

    asked = {kind(b) for b in chats}
    named = "NamedInventory" if masked else "Inventory"
    assert asked == (set(ASKED_BY) - {"Inventory", "NamedInventory"}) | {named}
    assert {b["model"] for b in chats} == {m.slug for m in MODELS.values()}
    readers = {b["model"] for b in chats if kind(b) == "Readings"}
    assert readers == {READER.slug, SECOND.slug}  # the second read was made
    for body in chats:
        model = model_of(body)
        assert body["provider"] == {
            "require_parameters": True,
            "data_collection": "deny",
            "zdr": True,
            "only": sorted(model.providers),
        }, kind(body)


def everything_but_images(request: httpx.Request) -> str:
    """A request's URL, headers and body, each image in the body left out (its
    base64 could hold any short string by chance; a name in an image is pixels)."""
    headers = "\n".join(f"{k}: {v}" for k, v in request.headers.items())
    body = IMAGE.sub(b"<image>", request.content).decode()
    return f"{request.url}\n{headers}\n{body}"


@pytest.mark.parametrize("masked", [False, True], ids=["off", "on"])
def test_no_request_of_a_whole_run_holds_a_student_s_name_file_name_or_key(
    runs: dict[bool, tuple[OpenRouter, Workspace]], masked: bool
) -> None:
    router, workspace = runs[masked]
    students = read_model(workspace.ingest_summary_json, IngestSummary).students
    forbidden: set[str] = set()
    for pdf in QUIZ_SUBMISSIONS:
        name = truth_of(pdf).student_name
        forbidden |= {name, *name.split(), pdf.name, pdf.stem}
    for student in students:
        key = student.student_key
        forbidden |= {student.student_name, key, key.rsplit("-", 1)[0]}
    assert len(students) == 3 and {s.student_name for s in students} == {
        truth_of(p).student_name for p in QUIZ_SUBMISSIONS
    }

    for request in router.requests:
        text = everything_but_images(request).casefold()
        assert not [f for f in forbidden if f.casefold() in text], request.url
    sessions = {b.get("session_id") for b in router.chats}
    assert sessions and all(s and s.startswith("ws:") for s in sessions)


def posted_text(body: dict[str, Any]) -> str:
    """Every text of a chat request's messages, one a line."""
    return "\n".join(
        part if isinstance(part, str) else part.get("text", "")
        for m in body["messages"]
        for part in ([m["content"]] if isinstance(m["content"], str) else m["content"])
    )


@pytest.mark.parametrize("masked", [False, True], ids=["off", "on"])
def test_names_a_model_wrote_are_posted_as_one_token_and_stored_as_written(
    runs: dict[bool, tuple[OpenRouter, Workspace]], masked: bool
) -> None:
    router, workspace = runs[masked]
    students = read_model(workspace.ingest_summary_json, IngestSummary).students
    sent = [(kind(b), first_ask(b), posted_text(b)) for b in router.chats]

    def each(asked: str, first: bool, holds: str) -> bool:
        found = [t for k, f, t in sent if k == asked and f is first]
        return bool(found) and all(holds in t for t in found)

    # The description in the resolve request.
    assert each("Resolution", True, f"a typed name, {TOKEN}")
    # The transcript line in each grade and second grade request of a student's
    # work, and in the audit with the rationale.
    student_work = [
        posted_text(b) for b in router.chats if kind(b) == "Grades" and images(b)
    ]
    assert student_work and all(f'"x = 4", "{TOKEN}"' in t for t in student_work)
    assert each("Decisions", True, f'"x = 4", "{TOKEN}"')
    assert each("Decisions", True, f"Not set up, says {TOKEN}.")
    # Invalid answers and their errors, repeated by the gateway's repair turn.
    assert each("Readings", False, f'"part_id": "{TOKEN}"')
    assert each("Readings", False, f"input_value='{TOKEN}'")
    assert each("Decisions", False, f'"awarded": "{TOKEN}"')
    assert each("Decisions", False, f"input_value='{TOKEN}'")
    # What is stored keeps what the model wrote.
    for student in students:
        page = workspace.student_page_json(student.student_key, 1).read_text()
        assert WRITTEN["description"] in page
        reading = workspace.reading_json(student.student_key, "Q2").read_text()
        assert json.dumps(WRITTEN["line"]) in reading


def test_only_the_commands_that_follow_ingest_give_the_gateway_the_class_s_names(
    runs: dict[bool, tuple[OpenRouter, Workspace]],
) -> None:
    router, _ = runs[False]

    assert set(router.given) == {
        ("prepare", frozenset()),
        ("grade", frozenset(CLASS)),
        ("regrade", frozenset(CLASS)),
        ("key verify", frozenset()),
    }


def images(body: dict[str, Any]) -> list[Image.Image]:
    return [
        Image.open(io.BytesIO(base64.b64decode(c["image_url"]["url"].split(",")[1])))
        for c in body["messages"][1]["content"]
        if c["type"] == "image_url"
    ]


def texts_of(body: dict[str, Any]) -> str:
    """A request but its images: its model, response model, system text and text
    parts."""
    parts = [c["text"] for c in body["messages"][1]["content"] if c["type"] == "text"]
    return json.dumps([body["model"], kind(body), body["messages"][0], parts])


def changed(on: Image.Image, off: Image.Image) -> tuple[int, int, int, int] | None:
    return ImageChops.difference(on.convert("RGB"), off.convert("RGB")).getbbox()


def area(box: tuple[int, int, int, int] | None) -> int:
    return (box[2] - box[0]) * (box[3] - box[1]) if box else 0


def test_with_names_masked_every_page_image_sent_after_the_map_has_them_blanked(
    runs: dict[bool, tuple[OpenRouter, Workspace]],
) -> None:
    plain = runs[False][0].chats
    blanked: dict[str, int] = {}

    for body in runs[True][0].chats:
        if kind(body) not in ("Readings", "Grades") or not images(body):
            continue
        # The same request without names masked: of the requests whose text is the
        # same (one per student), the one whose images differ least.
        alike = min(
            (b for b in plain if texts_of(b) == texts_of(body)),
            key=lambda b: sum(
                area(changed(x, y))
                for x, y in zip(images(body), images(b), strict=True)
            ),
        )
        for on, off in zip(images(body), images(alike), strict=True):
            box = changed(on, off)
            assert box, "an image of a page with a name went unblanked"
            assert on.convert("RGB").crop(box).getextrema() == ((0, 0),) * 3
            role = "second" if body["model"] == SECOND.slug else kind(body)
            blanked[role] = blanked.get(role, 0) + 1
    assert blanked.keys() == {"Readings", "second", "Grades"}


def test_with_names_masked_the_mapper_is_sent_each_page_whole(
    runs: dict[bool, tuple[OpenRouter, Workspace]],
) -> None:
    plain = [b["messages"][1] for b in runs[False][0].chats if kind(b) == "Inventory"]
    looks = [b for b in runs[True][0].chats if kind(b) == "NamedInventory"]

    assert len(looks) == len(plain) == 6  # three students, two pages each
    for body in looks:
        assert body["messages"][1] in plain  # the same page, outline and size


MASK_KEPT = (
    "ws/config.lock.toml has mask_names on, which holds once on: names are blanked"
    " though autograder2.toml has it off."
)


def test_names_stay_masked_in_a_workspace_once_a_grade_run_masked_them(
    runs: dict[bool, tuple[OpenRouter, Workspace]], tmp_path: Path
) -> None:
    """A grade run from a folder whose settings have mask_names off, in a copy of
    the masked run: every request is one the masked run made, so the call cache
    answers each and none is sent; the lock and the run report still say so."""
    root = tmp_path / "copy"
    shutil.copytree(runs[True][1].root.parent, root)
    router = OpenRouter()
    transport = httpx.MockTransport(router)
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(root)
        patch.setenv("OPENROUTER_API_KEY", "test-key")
        offline = functools.partial(Gateway, transport=transport)
        for where in ("autograder2.cli.Gateway", "autograder2.orchestrator.Gateway"):
            patch.setattr(where, offline)
        patch.setattr(
            "autograder2.orchestrator.recheck_providers",
            functools.partial(recheck_providers, transport=transport),
        )
        Path("autograder2.toml").write_text("strict_privacy = true\n")  # mask off

        result = CliRunner().invoke(app, ["grade", "subs", "--workspace", "ws"])

    assert result.exit_code == 0, result.output
    assert router.chats == []
    assert MASK_KEPT in result.stderr.splitlines()
    workspace = Workspace(root / "ws")
    assert read_lock(workspace.config_lock_toml).mask_names is True
    report = workspace.run_report_md.read_text().splitlines()
    assert any(line.startswith("Names masked (`mask_names`).") for line in report)
