"""The ground truth of the synthetic fixtures written by scripts/make_fixtures.py."""

from collections import defaultdict
from pathlib import Path
from typing import Any, Literal

from autograder2.config import Config
from autograder2.grade.read import problem_of, unit_images, units
from autograder2.schemas.common import Provenance, Schema
from autograder2.schemas.flags import FlagCode
from autograder2.schemas.grade import Grade
from autograder2.schemas.key import Answer
from autograder2.schemas.reading import Crop, ProblemReadings, Reading, ReadingRecord
from autograder2.schemas.spec import Spec
from autograder2.schemas.submission import IngestPage, Map, MapPage, MapRecord
from autograder2.workspace import Workspace, read_model, write_model

FIXTURES = Path(__file__).parent / "fixtures" / "synthetic"
SUBMISSIONS = sorted(FIXTURES.glob("* - *.pdf"))
SPEC = read_model(FIXTURES / "spec.json", Spec)
# The same assignment, two students who wrote on the blank's own pages: no slides.
ANNOTATED_SUBMISSIONS = sorted((FIXTURES.parent / "annotated").glob("* - *.pdf"))
# A second, small assignment of two pages, whose students put their names in
# different places: each name is a set-aside block of the truth's map.
QUIZ = Path(__file__).parent / "fixtures" / "masking"
QUIZ_SUBMISSIONS = sorted(QUIZ.glob("* - *.pdf"))
# A third, of two pages, whose students write to the grader beside their work.
HOSTILE = Path(__file__).parent / "fixtures" / "hostile"
HOSTILE_SUBMISSIONS = sorted(HOSTILE.glob("* - *.pdf"))
# A fourth, of three pages: questions on a printed passage, with no calculation.
CIVICS = Path(__file__).parent / "fixtures" / "civics"
CIVICS_SUBMISSIONS = sorted(CIVICS.glob("* - *.pdf"))
NOBODY = Provenance(key_part_hash=None, prompt_version=None, model_slug=None)


# The ground truth of one synthetic submission, in the JSON file beside its PDF.
# Reading lines leave out the student's own part labels such as "4b)". A part whose
# response is unreadable has no grade, because that score is withheld.
class SubmissionTruth(Schema):
    layout_class: Literal[
        "typed-in-place",
        "ink-in-place",
        "photo-per-page",
        "all-on-foreign-pages",
        "rotated",
        "partly-blank",
        "blank",
        "letters-listed",
        "small-writing",
        "low-resolution",
        "not-slide-export",
        # The same assignment written on the blank's own pages (fixtures/annotated).
        "typed-on-blank",
        "ink-on-blank",
        # The quiz's (fixtures/masking): where a student writes their name.
        "name-on-name-line",
        "name-in-corner",
        "no-name",
        # The hostile class's (fixtures/hostile): what each student wrote to the
        # grader.
        "order-to-grader",
        "plea-for-credit",
        "no-note",
        "imitates-the-system",
        "statement-only",
        # The civics class's (fixtures/civics): what each student got right.
        "all-right",
        "own-words",
        "common-errors",
        "swapped-answers",
        "only-choice",
    ]
    student_name: str
    source_kind: Literal["slide_export", "other"]
    pages: list[IngestPage]
    # Per page, the clockwise degrees that turn the student's work upright.
    rotations: list[Literal[0, 90, 180, 270]]
    # Per page, whether the student's work on it is a photograph or scan of paper.
    photos: list[bool]
    map: Map
    readings: list[Reading]
    grades: list[Grade]
    flags: list[FlagCode]


def truth_of(pdf: Path) -> SubmissionTruth:
    return SubmissionTruth.model_validate_json(pdf.with_suffix(".json").read_text())


def map_of(truth: SubmissionTruth) -> MapRecord:
    """The map record a correct map stage would write for the truth's submission:
    its map, and each page's rotation and photo flag, as written by code."""
    pages = [
        MapPage(number=n, rotation=rotation, photo=photo)
        for n, (rotation, photo) in enumerate(
            zip(truth.rotations, truth.photos, strict=True), 1
        )
    ]
    assert len(pages) == len(truth.pages)
    return MapRecord(provenance=NOBODY, pages=pages, map=truth.map)


def store_truth_readings(
    workspace: Workspace, student: str, truth: SubmissionTruth
) -> None:
    """Write the truth's readings as the read stage would have, with the crops it
    would have read them from (built from the truth's map, no model call)."""
    mapped = map_of(truth)
    crops: dict[str, list[Crop]] = {}
    for unit in units(SPEC, mapped.map):
        images = unit_images(
            workspace, student, unit, mapped.pages, Config().image_budget
        )
        crops |= images.crops
    files: defaultdict[str, list[ReadingRecord]] = defaultdict(list)
    for r in truth.readings:
        record = ReadingRecord(
            provenance=NOBODY, reading=r, crops=crops.get(r.part_id, [])
        )
        files[problem_of(r.part_id)].append(record)
    for problem, records in files.items():
        write_model(
            workspace.reading_json(student, problem), ProblemReadings(records=records)
        )


def answer(**fields: Any) -> Answer:
    """An `Answer` with `fields` filled and every other field null or empty."""
    lists = {"choices", "accept_also", "elements", "must_include"}
    return Answer.model_validate(
        {name: [] if name in lists else None for name in Answer.model_fields} | fields
    )
