"""Measure the leftover-work check on the fixture classes. Takes no arguments.

Each class's PDFs are ingested beside its blank, each student's true map is stored
and the check is run: a patch it finds then is a false flag. Then each response in
turn is left out of its student's map and the check is run again: the response is
found when a patch of leftover ink overlaps it. Prints, for each class, the pages
compared, the pages flagged under the true maps, and the responses found of those
left out on a compared page. No model is called.

Run from the project's folder: `uv run python scripts/measure_leftover.py`.
"""

import shutil
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # for tests.fixture_truth

from autograder2.grade.coverage import check_class  # noqa: E402
from autograder2.grade.ingest import ingest  # noqa: E402
from autograder2.prepare.parse import render_blank  # noqa: E402
from autograder2.schemas.submission import Coverage, MapRecord  # noqa: E402
from autograder2.workspace import Workspace, read_model, write_model  # noqa: E402
from tests.fixture_truth import map_of, truth_of  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures"
# Each class: its name, the folder of its students' PDFs, and its blank.
CLASSES = [
    ("slide exports, 10, and a scan", "synthetic", "synthetic"),
    ("slide exports, 3", "masking", "masking"),
    ("slide exports, 5", "hostile", "hostile"),
    ("slide exports, 5", "civics", "civics"),
    ("the blank's own pages, 2", "annotated", "synthetic"),
]


def overlaps(a: Sequence[float], b: Sequence[float]) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def measure(folder: Path, blank: Path, root: Path) -> tuple[int, int, int, int, int]:
    """Over the class in `folder`: its pages, those compared, those flagged under
    the true maps, and the responses found and left out on a compared page."""
    workspace = Workspace(root / "ws")
    workspace.review_md.parent.mkdir(parents=True)
    workspace.blank_pdf.parent.mkdir(parents=True)
    shutil.copyfile(blank, workspace.blank_pdf)
    render_blank(workspace)
    names = {truth_of(p).student_name: p for p in sorted(folder.glob("* - *.pdf"))}
    (root / "submissions").mkdir()  # the folder holds the blank and the key too
    for pdf in names.values():
        shutil.copyfile(pdf, root / "submissions" / pdf.name)
    students = ingest(root / "submissions", workspace).students
    maps = {s.student_key: map_of(truth_of(names[s.student_name])) for s in students}

    def checked(stored: dict[str, MapRecord]) -> dict[str, Coverage]:
        for key, record in stored.items():
            write_model(workspace.map_json(key), record)
        check_class(workspace, students)
        return {
            key: read_model(workspace.coverage_json(key), Coverage) for key in stored
        }

    pages = [p for found in checked(maps).values() for p in found.pages]
    compared = sum(p.not_compared is None for p in pages)
    flagged = sum(bool(p.patches) for p in pages)
    found = left_out = 0
    for at in range(max(len(m.map.entries) for m in maps.values())):
        short: dict[str, MapRecord] = {}
        gone = {}
        for key, full in maps.items():
            entries = list(full.map.entries)
            if at < len(entries):
                gone[key] = entries.pop(at)
            less = full.map.model_copy(update={"entries": entries})
            short[key] = full.model_copy(update={"map": less})
        for key, coverage in checked(short).items():
            if key not in gone:
                continue
            [page] = [p for p in coverage.pages if p.number == gone[key].page]
            if page.not_compared is None:
                left_out += 1
                found += any(overlaps(patch, gone[key].box) for patch in page.patches)
    return len(pages), compared, flagged, found, left_out


def main() -> None:
    print("class | pages compared | flagged under the true maps | responses found")
    for label, students, blank in CLASSES:
        with tempfile.TemporaryDirectory() as root:
            pages, compared, flagged, found, left_out = measure(
                FIXTURES / students, FIXTURES / blank / "blank.pdf", Path(root)
            )
        print(
            f"{students} ({label}) | {compared} of {pages} | {flagged}"
            f" | {found} of {left_out}"
        )


if __name__ == "__main__":
    main()
