"""Running a class.

`grade_class` maps, reads, reads again where the reader was unsure, grades and,
under a profile that does it, grades a second time the students of an ingest, one
stage over the whole class before the next, the students concurrent inside a
stage as tasks on one thread: pdfium, which the stages open PDFs with, is not
safe across threads. A student's failure in a stage, or in one unit of a stage, is
recorded with its traceback in the run log and the class goes on; the later stages
run on whatever files that student has. Then the class audit runs over every
student. Resuming is the call cache's work: nothing is skipped because a file
exists.

`privacy_problems` is the gate before the first student page is sent, `estimate`
is the dry run's cost estimate, and `uncached` counts what a re-grade would ask."""

import asyncio
import contextlib
import math
import sqlite3
import tempfile
from collections import defaultdict
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, fields
from decimal import Decimal
from functools import partial
from pathlib import Path

import httpx
from rich.console import Console
from rich.progress import MofNCompleteColumn, Progress

from autograder2.config import Config, Lock, Profile
from autograder2.grade.audit import MAX_CASES, audit_class
from autograder2.grade.coverage import check_class
from autograder2.grade.grade import grade_student
from autograder2.grade.map import map_student
from autograder2.grade.read import problem_of, read_student
from autograder2.grade.second import ROLE as SECOND
from autograder2.grade.second import read_again
from autograder2.grade.second_grade import PROFILES, grade_again
from autograder2.grade.second_grade import ROLE as SECOND_GRADE
from autograder2.imaging import render
from autograder2.llm.client import Gateway, StopError
from autograder2.llm.ledger import Ledger, Usage
from autograder2.llm.models import ModelInfo, recheck_providers
from autograder2.prepare.verify import CHECKER, COMPARED, REFEREE
from autograder2.schemas.key import Key
from autograder2.schemas.spec import CHOICE_TYPES, Part, Spec
from autograder2.schemas.submission import IngestRecord
from autograder2.workspace import Workspace, log_failure

# Each grade stage and the role whose model it sends student pages to.
STAGES = {"map": "mapper", "read": "reader", "second": SECOND, "grade": "grader"}
NO_USE = Usage(0, 0, Decimal(0))


async def privacy_problems(lock: Lock, api_key: str, strict: bool) -> list[str]:
    """Why student pages may not go to the grade roles' pinned endpoints now, or
    `[]` when they may. A check that cannot be completed is a problem: the gate
    fails closed."""
    missing = [role for role in STAGES.values() if role not in lock.models]
    if missing:
        return [f"{role}: no model is pinned in the lock" for role in missing]
    models = {role: lock.models[role] for role in STAGES.values()}
    try:
        found = await recheck_providers(models, api_key, strict_privacy=strict)
    except Exception as error:  # an answer the check could not take apart
        return [f"the pinned endpoints could not be verified ({type(error).__name__})"]
    return [
        problem
        for role in models
        for problem in found.get(role, [f"{role}: its endpoints were not verified"])
    ]


async def grade_class(
    workspace: Workspace,
    spec: Spec,
    key: Key,
    models: Mapping[str, ModelInfo],
    config: Config,
    api_key: str,
    students: Sequence[IngestRecord],
    stages: Sequence[str] = tuple(STAGES),
) -> list[tuple[str, str]]:
    """Map, read, read again where the reader was unsure, and grade `students` (the
    ingest's), or run only the `stages` named (`SECOND_GRADE` among them, after
    "grade"), showing each stage's progress and running cost, then audit the
    class. The earlier audit's files are removed only then: a run that stops before
    it leaves the class's findings, such as `key_suspect`, in force. Returns each
    (stage, student key) that failed."""
    keys = [s.student_key for s in students]
    budget = config.image_budget
    runs: dict[str, Callable[[Gateway, str], Awaitable[object]]] = {
        "map": lambda g, s: map_student(
            workspace, s, spec, g, models["mapper"], budget, config.mask_names
        ),
        "read": lambda g, s: read_student(
            workspace, s, spec, g, models["reader"], budget
        ),
        "second": lambda g, s: read_again(
            workspace, s, spec, key, g, models[SECOND], budget
        ),
        "grade": lambda g, s: grade_student(workspace, s, key, g, models["grader"]),
        SECOND_GRADE: lambda g, s: grade_again(workspace, s, key, g, models["grader"]),
    }
    failed: list[tuple[str, str]] = []
    progress = Progress(
        "{task.description}",
        MofNCompleteColumn(),
        "{task.fields[cost]}",
        console=Console(stderr=True),
    )
    tasks = {
        stage: progress.add_task(stage, total=len(students), cost="$0")
        for stage in stages
    }
    strict = config.strict_privacy
    names = [s.student_name for s in students]  # never posted
    async with Gateway(
        workspace.cache_sqlite, api_key, names=names, strict_privacy=strict
    ) as gw:
        with closing(sqlite3.connect(workspace.cache_sqlite)) as db, progress:
            ledger = Ledger(db)
            before = ledger.totals_by_role()
            # A student's stage loads every one of their pages before its first
            # request waits on the gateway, so no more start than it can serve.
            at_once = asyncio.Semaphore(gw.max_concurrency)

            async def one(stage: str, student: str) -> None:
                if gw.stopped:  # a failure no retry cures: the run ends, and says so
                    return
                try:
                    async with at_once:
                        await runs[stage](gw, student)
                except Exception as error:  # one student never stops the class
                    if not isinstance(error, StopError):  # the command says the stop
                        failed.append((stage, student))
                        log_failure(workspace, f"{stage} {student}", error)
                # The second grade's calls are booked under its own name; its
                # model is the grader's, which the gate checks for "grade".
                role = STAGES.get(stage, stage)
                now = ledger.totals_by_role().get(role, NO_USE).cost
                spent = now - before.get(role, NO_USE).cost
                progress.update(tasks[stage], advance=1, cost=f"${spent:.4f}")

            for stage in stages:
                await asyncio.gather(*(one(stage, s) for s in keys))
                if gw.stopped:  # no later stage, the check included
                    break
                if stage == "map":  # the class mapped: check it, in code
                    pages = {p.number for s in students for p in s.pages}
                    check = progress.add_task("check", total=len(pages), cost="")
                    check_class(workspace, students, partial(progress.advance, check))
            # On the same gateway: a reading is student work, sent only past the gate.
            if not gw.stopped:
                for old in workspace.audit_dir.glob("*.json"):
                    old.unlink()
                await audit_class(workspace, key, students, gw, models["grader"])
    return failed


@dataclass(frozen=True)
class _Scratch(Workspace):
    """A workspace's stored files, with its grade files and second grades written
    to `grades`, and its run log beside it."""

    grades: Path

    def grade_json(self, student: str, problem: str) -> Path:
        return self.grades / student / f"{problem}.json"

    def second_grade_json(self, student: str) -> Path:
        return self.grades / student / "second.json"

    @property
    def run_log(self) -> Path:
        return self.grades.parent / "run.log"


async def uncached(
    workspace: Workspace,
    key: Key,
    model: ModelInfo,
    students: Sequence[IngestRecord],
    profile: Profile,
) -> int:
    """How many requests the grade stage, and the second grade under a `profile`
    that does it, would make for `students` that the call cache does not answer.
    The stages run as they would, but each request that gets past the cache is
    counted and refused before it leaves, the cache is a copy and the grade files,
    second grades and run log go to a scratch folder, all inside the workspace
    (they hold text derived from student work), so nothing is sent and nothing
    stored changes. A request that would follow a refused one is not counted,
    but for the second grade of a problem whose first grade was refused."""
    asked = 0

    def refuse(request: httpx.Request) -> httpx.Response:
        nonlocal asked
        asked += 1
        return httpx.Response(400)

    with tempfile.TemporaryDirectory(prefix="dry-run-", dir=workspace.root) as folder:
        copy = Path(folder) / "cache.sqlite"
        if workspace.cache_sqlite.exists():
            stored = workspace.cache_sqlite.resolve().as_uri() + "?mode=ro"
            with (
                closing(sqlite3.connect(stored, uri=True)) as db,
                closing(sqlite3.connect(copy)) as to,
            ):
                db.backup(to)
        scratch = _Scratch(workspace.root, Path(folder) / "grades")
        # No endpoint is needed: every request is refused here.
        async with Gateway(
            copy,
            "",
            strict_privacy=False,
            requests_per_second=math.inf,
            transport=httpx.MockTransport(refuse),
        ) as gateway:
            for student in students:
                first = asked
                with contextlib.suppress(Exception):  # a refusal fails its problem
                    await grade_student(
                        scratch, student.student_key, key, gateway, model
                    )
                if profile in PROFILES:
                    # A first grade refused here leaves no grade to grade again,
                    # though the real run would ask for its second grade too.
                    asked += asked - first
                    with contextlib.suppress(Exception):  # as the first grade's
                        await grade_again(
                            scratch, student.student_key, key, gateway, model
                        )
    return asked


# --- the dry run's estimate ----------------------------------------------------------

# Per call, the tokens sent besides images (instructions, outline and JSON parts)
# and the tokens returned, reasoning included: the means over the calls recorded for
# the fixtures (the self-test's grader calls, "test", are text only). The
# checker's vendor counts image tokens its own way, and its text figure takes up
# the difference at the fixture's page size.
TOKENS: dict[str, tuple[int, int]] = {
    "parse page": (3116, 349),
    "stitch": (3806, 1591),
    "solve": (4052, 579),
    "check": (2070, 415),
    "referee": (2803, 155),
    "rubric": (3686, 1318),
    "test": (7599, 973),
    "map page": (3353, 637),
    "resolve": (3916, 748),
    "read": (4684, 461),
    "grade": (5703, 596),
    "audit": (4428, 420),  # text only: the two calls of audit_class.jsonl
}
# What is known only once the run is made, assumed: the share of read calls the
# second reader makes again (none on the fixture class, 5 of 12 on the one real
# submission measured), each priced as the read call it repeats;
# and the class audit's groups for each part a model grades (2 for 6 parts on the
# fixture class with one award altered), each asked once per MAX_CASES
# students.
SECOND_READS = 0.25
AUDIT_GROUPS = 0.2
# A mapped region as sent, in tokens: the fixture means for the reader (choice
# marks among them) and for the grader.
READ_REGION = 260
GRADE_CROP = 383
# An image costs one token per 28 x 28 px patch (Anthropic's vision docs; the
# fixture calls fit it exactly). shortcut: Claude's rule; measure again when a role
# is pinned to another vendor.
PATCH = 28


@dataclass(frozen=True)
class Shape:
    """The counts an assignment's calls follow from, every part answered: per
    assignment for solve and rubric, per student for read and grade."""

    problems: float  # solve calls
    solve_pages: float  # page images over all solve calls
    rubrics: float  # rubric calls: problems with a part that is not a choice
    reads: float  # read calls: pages with choice parts, problems with other parts
    read_pages: float  # whole pages shown over all read calls
    regions: float  # mapped regions read
    grades: float  # grade calls
    crops: float  # crops sent to the grader
    referees: float  # referee calls: problems with a part code cannot compare
    referee_pages: float  # page images over all referee calls


# The fixture assignment's shape (4 pages) per blank page, for a blank not parsed.
PER_PAGE = Shape(1.25, 1.75, 0.5, 0.75, 1.25, 2.25, 0.5, 1.5, 0.5, 1)


@dataclass
class Cost:
    calls: float = 0
    tokens_in: float = 0
    tokens_out: float = 0
    usd: Decimal = Decimal(0)


def shape(spec: Spec) -> Shape:
    """The counts the calls for `spec` follow from, as the stages group parts."""
    problems: defaultdict[str, list[Part]] = defaultdict(list)
    for part in spec.parts:
        problems[problem_of(part.id)].append(part)
    free = [
        others
        for parts in problems.values()
        if (others := [p for p in parts if p.response_type not in CHOICE_TYPES])
    ]
    choice_pages = {p.home_page for p in spec.parts if p.response_type in CHOICE_TYPES}
    refereed = [
        parts
        for parts in problems.values()
        if any(p.response_type not in COMPARED for p in parts)
    ]

    def pages(parts: list[Part]) -> int:
        return len(
            {p.home_page for p in parts} | {f.page for p in parts for f in p.figures}
        )

    return Shape(
        problems=len(problems),
        solve_pages=sum(map(pages, problems.values())),
        rubrics=len(free),
        reads=len(choice_pages) + len(free),
        read_pages=len(choice_pages) + sum(len({p.home_page for p in f}) for f in free),
        regions=len(spec.parts),
        grades=len(free),
        crops=sum(map(len, free)),
        referees=len(refereed),
        referee_pages=sum(map(pages, refereed)),
    )


def grade_cost(model: ModelInfo, spec: Spec, calls: float) -> Decimal:
    """What `calls` grade requests to `model` cost as `estimate` prices the grade
    stage: each with a grade call's measured text and output tokens and its share of
    the crops `spec` gives."""
    found = shape(spec)
    crops = found.crops * GRADE_CROP / found.grades if found.grades else 0
    text, out = TOKENS["grade"]
    return (
        Decimal(round(calls * (text + crops))) * model.prompt_price
        + Decimal(round(calls * out)) * model.completion_price
    )


def blank_sizes(blank: Path) -> list[tuple[int, int]]:
    """The size of each page image of `blank`, rendered as `parse` renders it."""
    with render.open_pdf(blank) as pdf:
        kind = "slide_export" if render.slide_export_sidebars(pdf) else "other"
        return [render.render_page(page, kind).image.size for page in pdf]


def image_tokens(size: tuple[int, int], budget: int) -> int:
    """What an image of `size` costs once reduced to fit the image budget."""
    width, height = size
    scale = min(1.0, budget / max(width, height))
    return math.ceil(round(width * scale) / PATCH) * math.ceil(
        round(height * scale) / PATCH
    )


def estimate(
    models: Mapping[str, ModelInfo],
    blank: Sequence[tuple[int, int]],
    spec: Spec | None,
    keyed: bool,
    students: Sequence[IngestRecord],
    budget: int,
    profile: Profile,
) -> dict[str, Cost]:
    """What prepare (nothing when `keyed`), map, read, the second read, grade, under
    a `profile` that does it the second grade, and the class audit will cost, by
    stage, from the blank's page sizes, the spec (or `PER_PAGE` without one), the
    students' pages, the models' prices and, for the second read and the audit,
    SECOND_READS and AUDIT_GROUPS. Nothing is sent."""
    found = (
        shape(spec)
        if spec
        else Shape(
            **{f.name: getattr(PER_PAGE, f.name) * len(blank) for f in fields(Shape)}
        )
    )
    # The second grade makes the grade stage's requests again.
    graded = ["grade", *([SECOND_GRADE] if profile in PROFILES else [])]
    stages = ("prepare", "map", "read", SECOND, *graded, "audit")
    costs = {stage: Cost() for stage in stages}

    def add(stage: str, role: str, kind: str, calls: float, images: float = 0) -> None:
        text, out = TOKENS[kind]
        sent, got = calls * text + images, calls * out
        cost = costs[stage]
        cost.calls += calls
        cost.tokens_in += sent
        cost.tokens_out += got
        cost.usd += Decimal(round(sent)) * models[role].prompt_price
        cost.usd += Decimal(round(got)) * models[role].completion_price

    pages = [image_tokens(size, budget) for size in blank]
    page = sum(pages) / len(pages)
    if not keyed:
        if spec is None:
            add("prepare", "parser", "parse page", len(pages), sum(pages))
            add("prepare", "parser", "stitch", 1)
        add("prepare", "solver", "solve", found.problems, found.solve_pages * page)
        add("prepare", CHECKER, "check", found.problems, found.solve_pages * page)
        referee_pages = found.referee_pages * page
        add("prepare", REFEREE, "referee", found.referees, referee_pages)
        add("prepare", "solver", "rubric", found.rubrics)
        # The rubric's self-test: the key's own solution graded, once a problem.
        add("prepare", "grader", "test", found.rubrics)
    for student in students:
        mine = [image_tokens((p.width_px, p.height_px), budget) for p in student.pages]
        # A page is shown beside the page of the blank it is known to be: the slide
        # an export says it is, or the blank's own page with the work added, taken
        # here to be any page of that blank page's size.
        shown = [
            pages[at - 1]
            for p in student.pages
            if (at := p.slide_number or p.number) <= len(pages)
            and (p.slide_number or (p.width_px, p.height_px) == blank[at - 1])
        ]
        add("map", "mapper", "map page", len(mine), sum(mine) + sum(shown))
        add("map", "mapper", "resolve", 1)
        overview = sum(mine) / len(mine)
        regions = found.read_pages * overview + found.regions * READ_REGION
        add("read", "reader", "read", found.reads, regions)
        again = SECOND_READS * found.reads
        add(SECOND, SECOND, "read", again, SECOND_READS * regions)
        for stage in graded:
            add(stage, "grader", "grade", found.grades, found.crops * GRADE_CROP)
    if len(students) > 1:  # `crops` counts the parts a model grades
        asked = math.ceil(len(students) / MAX_CASES)
        add("audit", "grader", "audit", AUDIT_GROUPS * found.crops * asked)
    return costs
