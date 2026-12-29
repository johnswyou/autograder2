"""Open questions and definitions, whose good answers differ: the key's solution
makes some of the points a student could make, and a complete answer that makes
others earns every point, with recorded calls to the real solver, rubric writer and
grader. Re-record (paid, about $0.15) with
`AUTOGRADER2_RECORD=1 uv run pytest tests/replay/test_open_question_replay.py`.
"""

import asyncio
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path

from reportlab.pdfgen.canvas import Canvas  # pyright: ignore[reportMissingTypeStubs]

from autograder2.llm.client import Gateway
from autograder2.prepare.assemble import assemble
from autograder2.prepare.rubric import write_rubric
from autograder2.prepare.selftest import graded, response
from autograder2.prepare.solve import solve
from autograder2.schemas.key import Answer
from autograder2.schemas.spec import Part, Spec
from autograder2.workspace import Workspace
from tests.pinned import GRADER, SOLVER

QUESTIONS = {
    "Q1": "Discuss the advantages and disadvantages of a written constitution.",
    "Q2": "What is erosion?",
    "Q3": "Explain why bees are important to farming.",
}
# Complete for a student of a first course, and not the points a list would hold.
COMPLETE = {
    "Q1": "One advantage is that children can study it at school, so people grow up"
    " knowing their rights.\nAnother is that a new government cannot quietly change"
    " how elections are run, because everyone can check the text.\nA disadvantage is"
    " that old wording can stop a country dealing with problems its writers never"
    " imagined.\nAnother is that lawyers argue for years about what a sentence"
    " means, and unelected judges end up deciding.",
    "Q2": "Erosion is the wearing away of rock and soil by water, wind or ice, which"
    " carry the pieces to somewhere else.",
    "Q3": "Bees carry pollen between flowers, and many crops such as apples and"
    " almonds only make fruit when that happens.\nFarmers with bees nearby get"
    " larger and better shaped fruit, which sells for more.\nFarmers also sell the"
    " honey and wax.",
}
WEAK = {
    "Q1": "A written constitution is good because it is written down.",
    "Q2": "Erosion is when rocks get old.",
    "Q3": "Bees are important because farms need them.",
}


def test_a_complete_answer_need_not_make_the_keys_points(
    tmp_path: Path, replay: Callable[[str], Gateway]
) -> None:
    workspace = Workspace(tmp_path / "ws")
    workspace.blank_pdf.parent.mkdir(parents=True)
    page = Canvas(str(workspace.blank_pdf), pagesize=(612, 792), invariant=1)
    for n, text in enumerate(QUESTIONS.values(), 1):
        page.drawString(72, 792 - 200 * n + 100, f"{n}. {text}")
    page.save()
    spec = Spec(
        parts=[
            Part(
                id=id,
                label=id[1:],
                prompt=text,
                response_type="explanation",
                home_page=1,
                band=[(n - 1) / 3, n / 3],
                figures=[],
                depends_on=[],
                options=[],
            )
            for n, (id, text) in enumerate(QUESTIONS.items(), 1)
        ]
    )
    nothing = Answer(
        choices=[],
        value=None,
        unit=None,
        rel_tol=None,
        accept_also=[],
        expression=None,
        elements=[],
        must_include=[],
    )

    async def scores() -> list[dict[str, Decimal]]:
        found: list[dict[str, Decimal]] = []
        async with replay("open_questions") as gateway:
            solutions = await solve(workspace, gateway, SOLVER, 1536, spec)
            rubrics = await write_rubric(workspace, gateway, SOLVER, spec, solutions)
            key = assemble(
                spec, solutions, rubrics, dict.fromkeys(QUESTIONS, "verified")
            )
            for answers in (COMPLETE, WEAK):
                mine = {id: response(id, text, nothing) for id, text in answers.items()}
                trials = await graded(
                    workspace, gateway, GRADER, key, mine, set(QUESTIONS)
                )
                assert {t.outcome for t in trials.values()} <= {"passed", "failed"}
                found.append(
                    {
                        p.id: 1
                        - sum(
                            (c.points - c.awarded for c in trials[p.id].lost), Decimal()
                        )
                        / sum(c.points for c in p.criteria)
                        for p in key.parts
                    }
                )
        return found

    complete, weak = asyncio.run(scores())
    assert complete == dict.fromkeys(QUESTIONS, Decimal(1)), complete
    assert max(weak.values()) <= Decimal("0.5"), weak
