"""The point allocator: points go to parts, in whole steps, so that they
sum exactly to the instructor's total or page maximums, or to the values printed
on the blank; a part's score is its points times the share of its criteria's
points earned, rounded to the step. No model call anywhere."""

import re
import shutil
from collections.abc import Mapping, Sequence
from decimal import Decimal
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from typer.testing import CliRunner

from autograder2.cli import app
from autograder2.grade.ingest import IngestSummary
from autograder2.grade.read import problem_of
from autograder2.prepare.key import (
    allocation,
    load_key,
    number,
    page_points,
    part_hash,
    point_problems,
    printed_constraint,
    printed_notes,
    rubric_md,
    save_key,
    scaled,
    weight,
)
from autograder2.report.report import Stored, points_of, score, sum_of
from autograder2.schemas.common import PrintedPoints, Provenance
from autograder2.schemas.grade import CriterionGrade, Grade, GradeRecord
from autograder2.schemas.key import Criterion, Key, KeyPart, PointConstraint, Policies
from autograder2.schemas.reading import FinalAnswer, Reading, ReadingRecord
from autograder2.schemas.spec import Spec
from autograder2.schemas.submission import IngestRecord
from autograder2.workspace import Workspace, write_model
from tests.fixture_truth import FIXTURES, NOBODY, answer

D = Decimal
KEY = Key.model_validate_json((FIXTURES / "key.json").read_text())
runner = CliRunner()


def part(id: str, page: int, *weights: Decimal | str) -> KeyPart:
    """A part on `page` with one criterion of each weight."""
    return KeyPart(
        id=id,
        label=id,
        home_page=page,
        response_type="other",
        depends_on=[],
        state="verified",
        prompt="p",
        answer=answer(),
        solution="s",
        criteria=[
            Criterion(
                id=f"{id}.c{n}",
                points=D(w),
                kind="method",
                requirement="r",
                partial=[],
                carry_forward=False,
            )
            for n, w in enumerate(weights, 1)
        ],
        common_errors=[],
    )


def keyed(parts: Sequence[KeyPart], step: str = "0.25", **points: object) -> Key:
    return Key(
        policies=Policies(point_step=D(step)),
        parts=list(parts),
        points=PointConstraint.model_validate(points) if points else None,
    )


def under(id: str, target: str) -> bool:
    """Whether the part `id` is the problem or part `target`, or lies below it."""
    return id == target or id.startswith(target + ".")


def with_points(key: Key, **points: object) -> Key:
    return key.model_copy(update={"points": PointConstraint.model_validate(points)})


def named(values: Mapping[str, object]) -> list[dict[str, object]]:
    """Printed points: each problem or part id with its value."""
    return [{"target": target, "points": value} for target, value in values.items()]


# An assignment in small: two multiple-choice problems that print no value, a
# problem of four parts that weigh 3, 3, 4 and 2, and a problem of one part.
PRINTED = [
    part("Q1", 1, "1"),
    part("Q2", 1, "1"),
    part("Q21.a", 2, "3"),
    part("Q21.b", 2, "1", "2"),
    part("Q21.c", 3, "4"),
    part("Q21.d", 3, "2"),
    part("Q24", 3, "2", "2"),
]


# --- by hand --------------------------------------------------------------------------


def test_the_worked_example_of_the_brief() -> None:
    # A 4-point page at 0.25 is 16 steps; the weights 9, 2, 2, 5 sum to 18.
    # 16 x (9, 2, 2, 5) / 18 = 8, 1.78, 1.78, 4.44: floors 8, 1, 1, 4 leave 2 steps,
    # which go to the two largest remainders (14/18 each): 8, 2, 2, 4 steps.
    key = keyed(
        [
            part("Q1", 1, "9"),
            part("Q2", 1, "2"),
            part("Q3", 1, "2"),
            part("Q4", 1, "5"),
        ],
        pages=["4"],
    )

    assert allocation(key) == {"Q1": 2, "Q2": D("0.5"), "Q3": D("0.5"), "Q4": 1}


def test_a_part_left_with_nothing_takes_a_step_from_the_later_of_equal_holders() -> (
    None
):
    # A 1-point page is 4 steps for weights 1, 9, 9 (sum 19): 4 x (1, 9, 9) / 19 =
    # 0.21, 1.89, 1.89. Floors 0, 1, 1 leave 2 steps for Q2 and Q3 (remainders 17,
    # 17 against Q1's 4): 0, 2, 2. Q1 has nothing, so it takes one step from the
    # lightest part holding the most; Q2 and Q3 hold 2 each and weigh the same, so
    # the later one, Q3, gives it up.
    key = keyed(
        [part("Q1", 1, "1"), part("Q2", 1, "9"), part("Q3", 1, "9")], pages=["1"]
    )

    assert allocation(key) == {"Q1": D("0.25"), "Q2": D("0.5"), "Q3": D("0.25")}


def test_the_step_comes_from_the_part_holding_the_most_not_the_lightest_above_one() -> (
    None
):
    # 5 steps for weights 1, 5, 10 (sum 16): 5 x (1, 5, 10) / 16 = 0.31, 1.56, 3.13.
    # Floors 0, 1, 3 leave 1 step, for Q2 (remainder 9, against 5 and 2): 0, 2, 3.
    # Q1 takes a step from Q3, the only part holding the most (3), not from Q2.
    key = keyed(
        [part("Q1", 1, "1"), part("Q2", 1, "5"), part("Q3", 1, "10")], pages=["1.25"]
    )

    assert allocation(key) == {"Q1": D("0.25"), "Q2": D("0.5"), "Q3": D("0.5")}


def test_of_the_parts_holding_the_most_the_lightest_gives_up_the_step() -> None:
    # 1.5 points is 6 steps for weights 15, 3, 18 (sum 36): 6 x (15, 3, 18) / 36 =
    # 2.5, 0.5, 3. Floors 2, 0, 3 leave 1 step; Q1 and Q2 tie on remainder 18 of 36,
    # so the earlier, Q1, takes it: 3, 0, 3. Q2 takes a step from the parts holding
    # the most, Q1 (weight 15) and Q3 (weight 18): the lighter, Q1, gives it up.
    # 2, 1, 3 steps: no heavier part ends below a lighter one (an earlier rule
    # gave 0.75, 0.25, 0.5).
    key = keyed(
        [part("Q1", 1, "15"), part("Q2", 1, "3"), part("Q3", 1, "18")], pages=["1.5"]
    )

    assert allocation(key) == {"Q1": D("0.5"), "Q2": D("0.25"), "Q3": D("0.75")}


def test_a_step_left_over_between_equal_remainders_goes_to_the_earlier_part() -> None:
    # 3 steps for two equal weights: 1.5 each, floors 1 and 1, and the step left
    # goes to Q1.
    key = keyed([part("Q1", 1, "2"), part("Q2", 1, "2")], pages=["0.75"])

    assert allocation(key) == {"Q1": D("0.5"), "Q2": D("0.25")}


def test_a_total_is_shared_by_all_parts_and_a_page_s_maximum_is_its_parts_sum() -> None:
    # 20 points is 80 steps for weights 3, 5, 4, 4 (16): 15, 25, 20, 20 steps.
    key = with_points(KEY, total="20")

    # The fixture's parts by page: Q1-Q3 (1 each), Q4.a 2 and Q4.b 3, Q4.c 2 and
    # Q5.a 2, Q5.b 2 and Q5.c 2. 80 x 1/16 = 5 steps, x 2/16 = 10, x 3/16 = 15.
    assert list(allocation(key).values()) == [
        D("1.25"),
        D("1.25"),
        D("1.25"),
        D("2.5"),
        D("3.75"),
        D("2.5"),
        D("2.5"),
        D("2.5"),
        D("2.5"),
    ]
    assert page_points(key) == {1: D("3.75"), 2: D("6.25"), 3: 5, 4: 5}


def test_a_printed_problem_value_is_shared_by_its_parts_and_the_rest_keep_theirs() -> (
    None
):
    # Q21's 10 points are 40 steps for the weights 3, 3, 4, 2 (12): 10, 10, 13.33,
    # 6.67. Floors 10, 10, 13, 6 leave 1 step, for Q21.d (remainder 8 of 12).
    key = keyed(PRINTED, printed=named({"Q21": 10, "Q24": 5}))

    assert allocation(key) == {
        "Q1": 1,
        "Q2": 1,
        "Q21.a": D("2.5"),
        "Q21.b": D("2.5"),
        "Q21.c": D("3.25"),
        "Q21.d": D("1.75"),
        "Q24": 5,
    }
    assert page_points(key) == {1: 2, 2: 5, 3: 10}
    assert point_problems(key, 3) == []


def test_a_printed_part_value_is_that_part_s_and_comes_out_of_its_problem_s() -> None:
    alone = keyed(PRINTED, printed=named({"Q21.a": 4}))
    # Q21.a takes its 4 of Q21's 10. The other 6 are 24 steps for the weights 3, 4,
    # 2 (9): 8, 10.67, 5.33. Floors 8, 10, 5 leave 1 step, for Q21.c.
    both = keyed(PRINTED, printed=named({"Q21": 10, "Q21.a": 4}))
    # Every part named, and the values add up to the problem's: it adds nothing.
    agreeing = named({"Q21": 10, "Q21.a": 4, "Q21.b": 3, "Q21.c": 2, "Q21.d": 1})

    assert list(allocation(alone).values()) == [1, 1, 4, 3, 4, 2, 4]
    assert list(allocation(both).values()) == [*(1, 1, 4, 2, D("2.75"), D("1.25"), 4)]
    assert list(allocation(keyed(PRINTED, printed=agreeing)).values()) == [
        *(1, 1, 4, 3, 2, 1, 4)
    ]


def test_with_no_constraint_each_part_is_worth_its_criteria() -> None:
    assert list(allocation(KEY).values()) == [1, 1, 1, 2, 3, 2, 2, 2, 2]
    assert page_points(KEY) == {1: 3, 2: 5, 3: 4, 4: 4}


@pytest.mark.parametrize(
    ("points", "earned", "weight", "score"),
    [
        ("1", "1", "3", "0.25"),  # a third of 1: 1.33 steps, down to 1
        ("1", "2", "3", "0.75"),  # two thirds of 1: 2.67 steps, up to 3
        ("1", "1", "8", "0.25"),  # 0.125 is half a step: a tie goes up
        ("1.5", "1", "4", "0.5"),  # 0.375 is 1.5 steps: up to 2
        ("2", "0", "9", "0"),  # nothing earned
        ("2", "9", "9", "2"),  # everything earned
        ("0.25", "1", "18", "0"),  # 0.0139 is under half a step
    ],
    ids=["a third", "two thirds", "a tie", "another tie", "nothing", "all", "tiny"],
)
def test_a_score_is_rounded_to_the_nearest_step_a_tie_up(
    points: str, earned: str, weight: str, score: str
) -> None:
    assert scaled(D(points), D(earned), D(weight), D("0.25")) == D(score)


def test_allocated_points_and_scores_are_in_their_shortest_form() -> None:
    # Unnormalised, 8 steps of 0.25 would be 2.00, and 42 steps 10.50.
    pages = allocation(with_points(KEY, pages=[6, 4, 3, 2]))
    alone = allocation(keyed([part("Q1", 1, "1")], pages=["10.5"]))

    assert [str(v) for v in pages.values()] == [
        *("2", "2", "2", "1.5", "2.5", "1.5", "1.5", "1", "1")
    ]
    assert str(alone["Q1"]) == "10.5"
    assert str(scaled(D("10.5"), D(1), D(1), D("0.25"))) == "10.5"
    assert [str(scaled(D(2), D(e), D(2), D("0.25"))) for e in (0, 1, 2)] == [
        *("0", "1", "2")
    ]


def test_under_a_constraint_the_rubric_calls_a_criterion_s_number_its_weight() -> None:
    rubric = rubric_md(with_points(KEY, pages=[6, 4, 3, 2]))
    plain = rubric_md(KEY)

    assert "## Q4.a: 4(a), page 2, 1.5 points\n" in rubric
    for c in (c for p in KEY.parts for c in p.criteria):
        assert f"- {c.id} (weight {number(c.points)}, " in rubric
        assert f"- {c.id} ({number(c.points)} point" in plain
    assert "  - weight 0.5 when: Only one of the two horizontal forces" in rubric
    assert "  - 0.5 points when: Only one of the two horizontal forces" in plain
    assert (
        "The weight beside each criterion and partial level counts only inside its"
        " part.\n" in rubric
    )
    assert "(weight " not in plain and "- weight " not in plain


# --- the constraint in the key --------------------------------------------------------


def hashes(key: Key) -> dict[str, str]:
    return {p.id: part_hash(p, key.policies) for p in key.parts}


def test_no_part_hash_depends_on_the_constraint() -> None:
    pages, total = with_points(KEY, pages=[6, 4, 3, 2]), with_points(KEY, total=20)
    printed = with_points(KEY, printed=named({"Q4": 10, "Q5.a": 3}))

    assert hashes(pages) == hashes(total) == hashes(printed) == hashes(KEY)


def test_the_constraint_is_written_at_the_end_of_key_yaml_and_left_out_when_unset(
    tmp_path: Path,
) -> None:
    path = tmp_path / "key.yaml"
    save_key(path, KEY)
    plain = path.read_text()
    path.write_text("# Checked by hand.\n" + plain)

    for points, block in [
        (
            {"pages": [6, "4.5", 3, 2]},
            "  pages:\n    - 6\n    - 4.5\n    - 3\n    - 2\n",
        ),
        ({"total": "20"}, "  total: 20\n"),
        (
            {"printed": named({"Q4": "7.5", "Q5.a": 2})},
            "  printed:\n    - target: Q4\n      points: 7.5\n"
            "    - target: Q5.a\n      points: 2\n",
        ),
    ]:
        key = with_points(KEY, **points)
        save_key(path, key)
        # Set, then replaced: only the field changes, and the comment stays.
        assert path.read_text() == "# Checked by hand.\n" + plain + "points:\n" + block
        assert load_key(path) == key
        assert hashes(load_key(path)) == hashes(KEY)

    save_key(path, KEY)

    assert "\npoints:" not in plain
    assert path.read_text() == "# Checked by hand.\n" + plain
    assert load_key(path).points is None


@pytest.mark.parametrize(
    "points",
    [
        {},
        {"total": 4, "pages": [4]},
        {"total": 4, "printed": named({"Q1": 4})},
        {"pages": [4], "printed": []},
    ],
)
def test_a_constraint_is_a_total_page_maximums_or_printed_points_and_only_one(
    points: dict[str, object],
) -> None:
    with pytest.raises(ValidationError, match="only one of a total, page maximums"):
        PointConstraint.model_validate(points)


# --- refusals -------------------------------------------------------------------------


def moved_off_page_4(key: Key) -> Key:
    parts = [
        p.model_copy(update={"home_page": 3}) if p.home_page == 4 else p
        for p in key.parts
    ]
    return key.model_copy(update={"parts": parts})


REFUSED = [
    (with_points(KEY, pages=[3, -1, 4, 4]), "page 2's maximum is -1, below zero"),
    (with_points(KEY, total=-4), "the total is -4, below zero"),
    (
        with_points(KEY, pages=[3, "5.1", 4, 4]),
        "page 2's maximum is 5.1, not a multiple of the point step 0.25",
    ),
    (
        with_points(KEY, total="15.1"),
        "the total is 15.1, not a multiple of the point step 0.25",
    ),
    (
        with_points(KEY, pages=[3, 5, 4, 4, 0]),
        "the key gives 5 page maximums and the blank has 4 pages",
    ),
    (
        with_points(moved_off_page_4(KEY), pages=[3, 5, 8, 4]),
        "page 4's maximum is 4, but page 4 has no part",
    ),
    (
        with_points(KEY, pages=["0.5", 5, 4, 4]),
        "page 1's maximum is 0.5: 2 steps of 0.25 for 3 parts, and each part needs one",
    ),
    (
        with_points(KEY, pages=[0, 5, 4, 4]),
        "page 1's maximum is 0: 0 steps of 0.25 for 3 parts, and each part needs one",
    ),
    (
        with_points(KEY, total=2),
        "the total is 2: 8 steps of 0.25 for 9 parts, and each part needs one",
    ),
    (
        with_points(KEY, pages=[3, 5, 4, "0.25"]),
        "page 4's maximum is 0.25: 1 step of 0.25 for 2 parts, and each part needs one",
    ),
    (
        with_points(KEY, printed=named({"Q4": "7.1"})),
        "Q4's printed value is 7.1, not a multiple of the point step 0.25",
    ),
    (
        with_points(KEY, printed=named({"Q4": "0.5"})),
        "Q4's printed value is 0.5: 2 steps of 0.25 for 3 parts, and each part needs"
        " one",
    ),
    (
        with_points(KEY, printed=named({"Q9": 3})),
        "Q9's printed value is 3, but Q9 has no part",
    ),
    (
        with_points(KEY, printed=named({"Q9": 0})),
        "Q9's printed value is 0, but Q9 has no part",
    ),
    (
        with_points(KEY, printed=named({"Q4": 7, "Q4.a": 2, "Q4.b": 3, "Q4.c": 1})),
        "Q4's printed value less its parts' own is 1, but the rest of Q4 has no part",
    ),
    (
        with_points(KEY, printed=named({"Q4": 4, "Q4.a": 2, "Q4.b": 3})),
        "Q4's printed value less its parts' own is -1, below zero",
    ),
    (
        with_points(
            KEY,
            printed=[{"target": "Q1", "points": 2}, {"target": "Q1", "points": 3}],
        ),
        "Q1 is named twice in the printed points",
    ),
]
REFUSED_IDS = [
    "page below zero",
    "total below zero",
    "page off the step",
    "total off the step",
    "wrong number of pages",
    "points but no part",
    "fewer steps than parts",
    "no step for parts",
    "total fewer steps than parts",
    "one step for two parts",
    "printed off the step",
    "printed fewer steps than parts",
    "printed for no part",
    "nothing printed for no part",
    "parts below their problem",
    "parts above their problem",
    "printed twice",
]


def refused_workspace(tmp_path: Path, key: Key) -> Workspace:
    """A workspace with the fixture blank (4 pages), spec and `key`, and an
    ingest of nobody: enough for `key check` and `report` to reach the key."""
    workspace = Workspace(tmp_path / "ws")
    workspace.spec_json.parent.mkdir(parents=True)
    shutil.copy(FIXTURES / "spec.json", workspace.spec_json)
    shutil.copy(FIXTURES / "blank.pdf", workspace.blank_pdf)
    save_key(workspace.key_yaml, key)
    write_model(
        workspace.ingest_summary_json,
        IngestSummary(
            students=[],
            duplicates=[],
            not_on_roster=[],
            missing_from_roster=[],
            ignored_files=0,
            unsafe_members=[],
            failed=[],
        ),
    )
    return workspace


@pytest.mark.parametrize(("key", "line"), REFUSED, ids=REFUSED_IDS)
def test_a_constraint_that_cannot_be_met_is_refused_in_one_line_naming_its_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: Key, line: str
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    workspace = refused_workspace(tmp_path, key)
    root = str(workspace.root)

    checked = runner.invoke(app, ["key", "check", "--workspace", root])
    reported = runner.invoke(app, ["report", "--workspace", root])

    assert checked.exit_code == 1
    assert checked.output.splitlines() == [line]
    assert reported.exit_code == 1
    assert isinstance(reported.exception, SystemExit)  # no traceback
    assert reported.stderr.splitlines() == [line]
    assert not (workspace.root / "out").exists()
    # Refused before anything else is read: no gold file, no Markdown written.
    for other in (["key", "render"], ["eval", "--gold", "none.csv"]):
        result = runner.invoke(app, [*other, "--workspace", root])
        assert (result.exit_code, result.stderr.splitlines()) == (1, [line])
    assert not workspace.rubric_md.exists()
    assert point_problems(key, 4) == [line]
    if "blank has" not in line:  # the page count is the blank's, not the key's
        with pytest.raises(ValueError, match=re.escape(line)):
            allocation(key)


def weightless(key: Key, page: int) -> Key:
    """`key` with every criterion of the parts on `page` worth nothing."""
    nothing = {"points": D(0), "partial": []}
    parts = [
        p.model_copy(
            update={"criteria": [c.model_copy(update=nothing) for c in p.criteria]}
        )
        if p.home_page == page
        else p
        for p in key.parts
    ]
    return key.model_copy(update={"parts": parts})


def test_a_page_whose_parts_weigh_nothing_is_refused_with_its_page_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    line = (
        "page 3's maximum is 4, but the parts of page 3 have no criterion points to"
        " share it by"
    )
    key = with_points(weightless(KEY, 3), pages=[3, 5, 4, 4])
    workspace = refused_workspace(tmp_path, key)
    root = str(workspace.root)

    for command in (["report"], ["key", "render"], ["eval", "--gold", "none.csv"]):
        result = runner.invoke(app, [*command, "--workspace", root])
        assert (result.exit_code, result.stderr.splitlines()) == (1, [line])
    checked = runner.invoke(app, ["key", "check", "--workspace", root])
    # Beside the key's own lines for criteria worth 0 points.
    assert checked.exit_code == 1 and line in checked.output.splitlines()
    with pytest.raises(ValueError, match=re.escape(line)):
        allocation(key)
    # Under a total, one weightless page among others is shared nothing but a step.
    shared = allocation(with_points(weightless(KEY, 3), total=20))
    assert (shared["Q4.c"], shared["Q5.a"]) == (D("0.25"), D("0.25"))


# --- properties -----------------------------------------------------------------------

STEPS = [D("0.1"), D("0.25"), D("0.5"), D("1"), D("2")]


@st.composite
def constrained(draw: st.DrawFn) -> Key:
    """A key whose parts lie on random pages with random weights in steps, and a
    random constraint that can be met: page maximums or a total of at least one
    step per part, or printed values for some problems, some parts or both."""
    step = draw(st.sampled_from(STEPS))
    pages = draw(st.integers(1, 6))
    parts: list[KeyPart] = []
    for q in range(1, draw(st.integers(1, 5)) + 1):
        subs = draw(st.integers(0, 3))
        for id in [f"Q{q}"] if subs == 0 else [f"Q{q}.{'abc'[i]}" for i in range(subs)]:
            weights = [
                step * draw(st.integers(1, 12)) for _ in range(draw(st.integers(1, 3)))
            ]
            parts.append(part(id, draw(st.integers(1, pages)), *weights))
    # Often scarce: barely one step per part, where a part is left with nothing.
    extra = st.one_of(st.integers(0, 2), st.integers(0, 60))
    kind = draw(st.sampled_from(["total", "pages", "printed"]))
    if kind == "total":
        total = step * (len(parts) + draw(extra))
        return keyed(parts, str(step), total=total)
    if kind == "printed":
        values: dict[str, Decimal] = {}
        for problem in dict.fromkeys(problem_of(p.id) for p in parts):
            mine = [p.id for p in parts if problem_of(p.id) == problem]
            own = {
                id: step * (1 + draw(extra))
                for id in mine
                if id != problem and draw(st.booleans())
            }
            if draw(st.booleans()):  # the problem prints a value too
                rest = len(mine) - len(own)
                left = step * (rest + draw(extra)) if rest else D(0)
                values[problem] = sum(own.values(), left)
            values |= own
        return keyed(parts, str(step), printed=named(values))
    counts = [sum(p.home_page == n for p in parts) for n in range(1, pages + 1)]
    maxima = [step * (n + draw(extra)) if n else D(0) for n in counts]
    return keyed(parts, str(step), pages=maxima)


@settings(deadline=None, max_examples=300)
@given(key=constrained())
def test_allocated_points_always_sum_exactly_to_the_constraint(key: Key) -> None:
    points, step = allocation(key), key.policies.point_step
    assert key.points is not None

    if key.points.total is not None:
        assert sum(points.values(), D(0)) == key.points.total
    elif key.points.printed is not None:
        for printed in key.points.printed:
            below = [points[p.id] for p in key.parts if under(p.id, printed.target)]
            assert sum(below, D(0)) == printed.points
        for p in key.parts:  # with no printed value above it, its own weight
            if not any(under(p.id, x.target) for x in key.points.printed):
                assert points[p.id] == weight(p)
    else:
        for n, maximum in enumerate(key.points.pages or [], 1):
            on_page = [points[p.id] for p in key.parts if p.home_page == n]
            assert sum(on_page, D(0)) == maximum
            assert page_points(key).get(n, D(0)) == maximum
    assert list(points) == [p.id for p in key.parts]
    assert all(v > 0 and v % step == 0 for v in points.values())
    # Nothing but the key and the constraint: the same input, read back, gives the
    # same points.
    assert allocation(Key.model_validate_json(key.model_dump_json())) == points
    assert point_problems(key, len(key.points.pages or [])) == []


@settings(deadline=None, max_examples=1000)
@given(key=constrained())
def test_no_heavier_part_gets_fewer_points_than_a_lighter_one_it_shares_with(
    key: Key,
) -> None:
    points = allocation(key)
    assert key.points is not None
    pages = sorted({p.home_page for p in key.parts})
    if key.points.total is not None:
        groups = [key.parts]
    elif key.points.printed is not None:
        # Parts share with those under the same nearest printed value.
        targets = [x.target for x in key.points.printed]
        nearest = {
            p.id: max((t for t in targets if under(p.id, t)), key=len, default=None)
            for p in key.parts
        }
        groups = [[p for p in key.parts if nearest[p.id] == t] for t in targets]
    else:
        groups = [[p for p in key.parts if p.home_page == n] for n in pages]

    for group in groups:
        for a in group:
            for b in group:
                if weight(a) > weight(b):
                    assert points[a.id] >= points[b.id], (
                        [weight(p) for p in group],
                        [points[p.id] for p in group],
                        key.points,
                    )


def test_printed_values_that_cannot_be_used_are_left_out_and_named() -> None:
    printed = [
        PrintedPoints(target=target, points=D(value))
        for target, value in [
            ("Q21", "10"),  # its parts print 11 in all
            ("Q21.a", "4"),
            ("Q21.b", "3"),
            ("Q21.c", "2"),
            ("Q21.d", "2"),
            ("Q24", "5.1"),
            ("Q1", "1"),
            ("Q1", "2"),
            ("Q9", "3"),
            ("Q2", "2"),
            ("Q2", "2"),  # the same value twice is one value
        ]
    ]

    constraint, notes = printed_constraint(printed, PRINTED, D("0.25"))

    assert constraint == PointConstraint.model_validate(
        {"printed": named({"Q21.a": 4, "Q21.b": 3, "Q21.c": 2, "Q21.d": 2, "Q2": 2})}
    )
    assert notes == [
        "Q1 prints more than one value (1, 2): none is applied.",
        "Q21 prints 10 points, which does not fit the values its parts print: theirs"
        " are applied, and Q21's is not.",
        "Q24's printed value is 5.1, not a multiple of the point step 0.25. It is not"
        " applied.",
        "Q9's printed value is 3, but Q9 has no part. It is not applied.",
    ]
    assert list(allocation(keyed(PRINTED)).values()) == [1, 1, 3, 3, 4, 2, 4]
    applied = keyed(PRINTED).model_copy(update={"points": constraint})
    assert list(allocation(applied).values()) == [1, 2, 4, 3, 2, 2, 4]


def test_a_problem_value_its_parts_add_up_to_stands_and_nothing_printed_is_none() -> (
    None
):
    agreeing = [
        PrintedPoints(target=target, points=D(value))
        for target, value in [("Q21", 10), ("Q21.a", 4), ("Q21.b", 6), ("Q24", 5)]
    ]

    # Q21.c and Q21.d have nothing left to share, so Q21's 10 does not fit.
    constraint, notes = printed_constraint(agreeing, PRINTED, D("0.25"))

    assert constraint is not None and constraint.printed == [
        agreeing[1],
        agreeing[2],
        agreeing[3],
    ]
    assert len(notes) == 1 and notes[0].startswith("Q21 prints 10 points, which")
    whole = [*agreeing[:2], PrintedPoints(target="Q21.b", points=D(3)), agreeing[3]]
    assert printed_constraint(whole, PRINTED, D("0.25")) == (
        PointConstraint(printed=whole),
        [],
    )
    assert printed_constraint([], PRINTED, D("0.25")) == (None, [])
    # A value that is wrong in itself is named for that, not for its parts' values.
    off = [PrintedPoints(target="Q21", points=D("10.1")), agreeing[1]]
    assert printed_constraint(off, PRINTED, D("0.25")) == (
        PointConstraint(printed=[agreeing[1]]),
        [
            "Q21's printed value is 10.1, not a multiple of the point step 0.25. It"
            " is not applied."
        ],
    )


def test_the_notes_on_printed_points_are_for_a_key_that_applies_them() -> None:
    unread = "Page 2: the parser read a point value of 15."
    spec = Spec(
        parts=[],
        printed_points=[
            PrintedPoints(target="Q21", points=D(10)),
            PrintedPoints(target="Q24", points=D("5.1")),
        ],
        unconfirmed_points=[unread],
        printed_total=D(20),
    )
    applied, _ = printed_constraint(spec.printed_points, PRINTED, D("0.25"))
    key = keyed(PRINTED).model_copy(update={"points": applied})

    # Q1 and Q2 at 1 each, Q21 at its 10, and Q24 at its weight of 4.
    assert printed_notes(spec, key) == [
        unread,
        "Q24's printed value is 5.1, not a multiple of the point step 0.25. It is not"
        " applied.",
        "The blank prints a total of 20 points, and the key's points add up to 16.",
    ]
    agreeing = spec.model_copy(update={"printed_total": D(16)})
    assert len(printed_notes(agreeing, key)) == 2
    # Points set another way, or printed points declined, are the instructor's own.
    assert printed_notes(spec, keyed(PRINTED, total=20)) == []
    assert printed_notes(spec, keyed(PRINTED)) == []
    assert printed_notes(Spec(parts=[]), keyed(PRINTED)) == []


@settings(deadline=None, max_examples=300)
@given(key=constrained(), data=st.data())
def test_whatever_the_blank_prints_the_points_applied_can_be_met(
    key: Key, data: st.DataObject
) -> None:
    step = key.policies.point_step
    ids = [p.id for p in key.parts]
    targets = st.sampled_from([*ids, *(problem_of(id) for id in ids), "Q99"])
    values = st.integers(0, 80).map(lambda n: step * n / 2)  # half of them off it
    printed = data.draw(
        st.lists(st.builds(PrintedPoints, target=targets, points=values), max_size=8)
    )

    constraint, notes = printed_constraint(printed, key.parts, step)

    applied = key.model_copy(update={"points": constraint})
    assert point_problems(applied) == []
    assert sum(allocation(applied).values(), D(0)) >= 0  # and it allocates
    # Every target is applied or named in a line, never dropped in silence.
    kept = constraint.printed or [] if constraint else []
    assert len(kept) + len(notes) == len({p.target for p in printed})
    assert all(p in printed for p in kept)


def stored(key: Key, earned: Mapping[str, Sequence[Decimal]]) -> Stored:
    """A student whose every part is read and graded under `key`, earning
    `earned[part]` on its criteria."""
    nothing = FinalAnswer(choices=[], value=None, unit=None, expression=None)
    readings = {
        p.id: ReadingRecord(
            provenance=NOBODY,
            reading=Reading(
                part_id=p.id,
                status="answered",
                medium="typed",
                lines=["x"],
                final_answer=nothing,
                elements=[],
                uncertain=[],
                addressed_to_grader=[],
                legibility="clear",
            ),
            crops=[],
        )
        for p in key.parts
    }
    grades = {
        p.id: GradeRecord(
            provenance=Provenance(
                key_part_hash=part_hash(p, key.policies),
                prompt_version=None,
                model_slug=None,
            ),
            grade=Grade(
                part_id=p.id,
                criteria=[
                    CriterionGrade(
                        id=c.id,
                        awarded=a,
                        evidence_line=None,
                        evidence_element=None,
                        rationale="",
                        feedback="",
                    )
                    for c, a in zip(p.criteria, earned[p.id], strict=True)
                ],
                transcript_dispute=None,
                belongs_elsewhere=None,
                code_overruled=None,
            ),
            check=None,
            reading_digest=None,
        )
        for p in key.parts
    }
    student = IngestRecord(
        student_name="A Student", student_key="s", source_kind="other", pages=[]
    )
    return Stored(student, readings, grades)


@settings(deadline=None, max_examples=200)
@given(key=constrained(), data=st.data())
def test_scores_stay_on_the_step_within_the_points_and_every_sum_agrees(
    key: Key, data: st.DataObject
) -> None:
    step = key.policies.point_step
    earned = {
        p.id: [
            step * data.draw(st.integers(0, int(c.points / step))) for c in p.criteria
        ]
        for p in key.parts
    }
    points = allocation(key)

    scores = score(key, stored(key, earned))

    for s in scores:
        assert s.awarded is not None
        assert 0 <= s.awarded <= points[s.part.id] and s.awarded % step == 0
        weight = sum((c.points for c in s.part.criteria), D(0))
        got = sum(earned[s.part.id], D(0))
        # Never less for more earned, up to everything.
        more = min(got + step, weight)
        assert scaled(points[s.part.id], more, weight, step) >= s.awarded
        assert scaled(points[s.part.id], weight, weight, step) == points[s.part.id]
    total = sum((s.awarded or D(0) for s in scores), D(0))
    pages = sorted({p.home_page for p in key.parts})
    by_page = [sum_of(s for s in scores if s.part.home_page == n) for n in pages]
    problems = dict.fromkeys(problem_of(p.id) for p in key.parts)
    by_problem = [
        sum_of(s for s in scores if problem_of(s.part.id) == q) for q in problems
    ]
    assert sum((c or D(0) for c in by_page), D(0)) == total
    assert sum((c or D(0) for c in by_problem), D(0)) == total
    maxima = page_points(key)
    for n, cell in zip(pages, by_page, strict=True):
        assert cell is not None and cell <= maxima[n]
    for q, cell in zip(problems, by_problem, strict=True):
        parts = [p for p in key.parts if problem_of(p.id) == q]
        assert cell is not None and cell <= points_of(key, parts)
