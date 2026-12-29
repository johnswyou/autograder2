"""Flags on a student and part, and their severities."""

from collections.abc import Mapping
from enum import StrEnum
from typing import Final, Literal

from autograder2.schemas.common import PartId, Schema, StudentKey


class FlagCode(StrEnum):
    KEY_UNVERIFIED = "key_unverified"
    KEY_SUSPECT = "key_suspect"
    UNREADABLE = "unreadable"
    READERS_DISAGREE = "readers_disagree"
    GRADERS_DISAGREE = "graders_disagree"
    UNREAD_WORK = "unread_work"
    ADDRESSED_TO_GRADER = "addressed_to_grader"
    INCOMPLETE = "incomplete"
    UNCLAIMED_WORK = "unclaimed_work"
    UNANSWERED_UNCHECKED = "unanswered_unchecked"
    NOT_DRAWN = "not_drawn"
    WEAK_ATTRIBUTION = "weak_attribution"
    HARD_TO_READ = "hard_to_read"
    LOW_RESOLUTION = "low_resolution"
    TRANSCRIPT_DISPUTE = "transcript_dispute"
    CODE_OVERRULED = "code_overruled"
    AUDIT_CHANGED = "audit_changed"


Severity = Literal["high", "medium", "low"]

SEVERITY: Final[Mapping[FlagCode, Severity]] = {
    FlagCode.KEY_UNVERIFIED: "high",
    FlagCode.KEY_SUSPECT: "high",
    FlagCode.UNREADABLE: "high",
    FlagCode.READERS_DISAGREE: "high",
    FlagCode.GRADERS_DISAGREE: "high",
    FlagCode.UNREAD_WORK: "high",
    FlagCode.ADDRESSED_TO_GRADER: "high",
    FlagCode.INCOMPLETE: "high",
    FlagCode.UNCLAIMED_WORK: "medium",
    FlagCode.UNANSWERED_UNCHECKED: "medium",
    FlagCode.NOT_DRAWN: "medium",
    FlagCode.WEAK_ATTRIBUTION: "medium",
    FlagCode.HARD_TO_READ: "medium",
    FlagCode.LOW_RESOLUTION: "medium",
    FlagCode.TRANSCRIPT_DISPUTE: "medium",
    FlagCode.CODE_OVERRULED: "low",
    FlagCode.AUDIT_CHANGED: "low",
}


# The part id is null for a flag on a whole submission; the student key is null
# for a flag on every student, such as key_unverified.
class Flag(Schema):
    code: FlagCode
    part_id: PartId | None
    student_key: StudentKey | None
    detail: str

    @property
    def severity(self) -> Severity:
        return SEVERITY[self.code]
