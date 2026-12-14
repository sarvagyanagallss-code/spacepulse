from dataclasses import dataclass, field
from typing import List, Optional

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
HOURS = [8, 9, 10, 11, 12, 14, 15, 16, 17]  # 9 standard academic 1-hour slots
HOUR_LABELS = [f"{h:02d}:00–{h + 1:02d}:00" for h in HOURS]


@dataclass(frozen=True)
class Room:
    room_id: str
    building: str
    capacity: int
    room_type: str  # "Lecture Hall", "Seminar Room", "Lab"
    has_ac: bool
    has_projector: bool
    has_power_outlets: bool


@dataclass
class ScheduleEntry:
    room_id: str
    building: str
    day_idx: int
    slot_idx: int
    course_code: Optional[str] = None
    enrollment: int = 0

    @property
    def is_occupied(self) -> bool:
        return self.course_code is not None and self.course_code != ""


@dataclass
class OverrideRule:
    """Manual override for real-world timetable changes (room moves / cancellations)."""

    rule_id: str
    day_idx: int
    slot_idx: int
    from_room: str
    to_room: Optional[str]  # None means class cancelled
    course_code: str
    enrollment: int
    reason: str


@dataclass
class RecommendationWeights:
    distance: float = 0.30
    contiguous_hours: float = 0.30
    amenities: float = 0.20
    quietness: float = 0.20

    def normalized(self) -> "RecommendationWeights":
        total = self.distance + self.contiguous_hours + self.amenities + self.quietness
        if total <= 0:
            return RecommendationWeights()
        return RecommendationWeights(
            distance=self.distance / total,
            contiguous_hours=self.contiguous_hours / total,
            amenities=self.amenities / total,
            quietness=self.quietness / total,
        )


@dataclass
class ReallocationMove:
    day: str
    slot: str
    course_code: str
    enrollment: int
    old_room: str
    old_capacity: int
    new_room: str
    new_capacity: int
    seat_waste_saved: int


@dataclass
class ReallocationReport:
    moves: List[ReallocationMove] = field(default_factory=list)
    before_avg_fill_rate: float = 0.0
    after_avg_fill_rate: float = 0.0
    total_seat_waste_saved: int = 0
    large_halls_freed: int = 0
