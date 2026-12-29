"""One student's submission: the ingest record and the map.

`Map` is built from what the resolve call returns. `MapRecord` is what is stored:
the map, the facts found about each page, and the provenance.
"""

from typing import Annotated, Literal

from pydantic import (
    BeforeValidator,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
)
from pydantic.json_schema import SkipJsonSchema

from autograder2.schemas.common import Box, PartId, Provenance, Schema, StudentKey


class IngestPage(Schema):
    number: PositiveInt
    # Size of the page image: the slide's own image where the PDF is a slide export.
    width_px: PositiveInt
    height_px: PositiveInt
    slide_number: PositiveInt | None
    native_ppi: PositiveFloat | None
    # Annotations of the PDF page that its image does not show: a comment's text, or
    # a drawing with no picture of itself. None counted in a record stored before.
    left_out: SkipJsonSchema[NonNegativeInt] = 0


# A record stored before the kind was renamed calls a slide export "classkick".
def _kind(value: object) -> object:
    return "slide_export" if value == "classkick" else value


class IngestRecord(Schema):
    student_name: str
    student_key: StudentKey
    source_kind: Annotated[Literal["slide_export", "other"], BeforeValidator(_kind)]
    pages: list[IngestPage]


# What a map entry's part was attributed by, strongest first.
Basis = Literal["student_label", "position", "content"]
# `continuation` carries on a response that starts in another entry.
Role = Literal["work", "continuation"]
Confidence = Literal["high", "medium", "low"]


# Where one part's response sits.
class MapEntry(Schema):
    part_id: PartId
    page: PositiveInt
    box: Box
    basis: Basis
    role: Role
    confidence: Confidence


# Added work that no part claims, such as a name or a doodle, and why.
class SetAside(Schema):
    page: PositiveInt
    box: Box
    reason: str


class Map(Schema):
    entries: list[MapEntry]
    unanswered: list[PartId]
    set_aside: list[SetAside]


# What the mapper found about one page of the submission as a whole.
class MapPage(Schema):
    # A map stored before names could be masked leaves `names` out.
    model_config = ConfigDict(
        json_schema_mode_override="serialization",
        json_schema_serialization_defaults_required=True,
    )

    number: PositiveInt
    # Clockwise degrees that turn the student's work upright.
    rotation: Literal[0, 90, 180, 270]
    # Whether the student's work on the page is a photograph or scan of paper.
    photo: bool
    # Where a student's name is, found only with names masked: blanked in every
    # image of the page sent after the map.
    names: list[Box] = Field(default_factory=list[list[float]])
    # Where a name overlaps a mapped response, so is left whole: a mask never
    # covers a response.
    names_on_responses: list[Box] = Field(default_factory=list[list[float]])


class MapRecord(Schema):
    provenance: Provenance
    pages: list[MapPage]
    map: Map


# A check stored before pages of every source were compared left a page out as
# "not classkick": now, as then, a page that lines up with no other.
def _reason(value: object) -> object:
    return "other rendering" if value == "not classkick" else value


# One page of a submission against the blank's page or its class's background.
class CoveragePage(Schema):
    number: PositiveInt
    # Why the page was not compared; null when it was.
    not_compared: Annotated[
        Literal["few comparable", "other rendering", "unreadable", "check failed"]
        | None,
        BeforeValidator(_reason),
    ]
    # Each patch of dense ink that no region of the map claims.
    patches: list[Box]


# Where a student's ink lies outside every region of the map, for the map record
# whose digest it holds.
class Coverage(Schema):
    map_digest: str
    pages: list[CoveragePage]
