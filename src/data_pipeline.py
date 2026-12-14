import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.models import DAYS, HOURS, OverrideRule, Room

# Pairwise walking time in minutes between campus complexes
BUILDING_DISTANCES: Dict[str, Dict[str, float]] = {
    "Nalanda Complex": {
        "Nalanda Complex": 0.0,
        "Vikramshila": 4.5,
        "Main Building": 7.0,
        "CS & AI Block": 5.5,
        "Management Wing": 6.0,
    },
    "Vikramshila": {
        "Nalanda Complex": 4.5,
        "Vikramshila": 0.0,
        "Main Building": 4.0,
        "CS & AI Block": 3.5,
        "Management Wing": 5.0,
    },
    "Main Building": {
        "Nalanda Complex": 7.0,
        "Vikramshila": 4.0,
        "Main Building": 0.0,
        "CS & AI Block": 3.0,
        "Management Wing": 4.5,
    },
    "CS & AI Block": {
        "Nalanda Complex": 5.5,
        "Vikramshila": 3.5,
        "Main Building": 3.0,
        "CS & AI Block": 0.0,
        "Management Wing": 4.0,
    },
    "Management Wing": {
        "Nalanda Complex": 6.0,
        "Vikramshila": 5.0,
        "Main Building": 4.5,
        "CS & AI Block": 4.0,
        "Management Wing": 0.0,
    },
}

ROOM_CATALOG: List[Room] = [
    # Nalanda Complex (high-capacity classroom complex)
    Room("NR-111", "Nalanda Complex", 180, "Lecture Hall", True, True, True),
    Room("NR-112", "Nalanda Complex", 180, "Lecture Hall", True, True, False),
    Room("NR-121", "Nalanda Complex", 120, "Lecture Hall", True, True, True),
    Room("NR-122", "Nalanda Complex", 120, "Lecture Hall", True, True, False),
    Room("NR-211", "Nalanda Complex", 75, "Seminar Room", True, True, True),
    Room("NR-212", "Nalanda Complex", 60, "Seminar Room", False, True, True),
    Room("NR-311", "Nalanda Complex", 45, "Seminar Room", True, False, True),
    # Vikramshila (auditoria & mid-size rooms)
    Room("V-1", "Vikramshila", 220, "Lecture Hall", True, True, True),
    Room("V-2", "Vikramshila", 150, "Lecture Hall", True, True, True),
    Room("V-3", "Vikramshila", 90, "Lecture Hall", True, True, False),
    Room("V-4", "Vikramshila", 60, "Seminar Room", True, True, True),
    Room("V-5", "Vikramshila", 40, "Seminar Room", False, True, False),
    # Main Building (heritage lecture rooms)
    Room("S-301", "Main Building", 140, "Lecture Hall", False, True, False),
    Room("S-302", "Main Building", 100, "Lecture Hall", False, True, True),
    Room("F-116", "Main Building", 65, "Seminar Room", True, True, False),
    Room("F-142", "Main Building", 45, "Seminar Room", False, False, True),
    # CS & AI Block (modern seminar rooms & labs)
    Room("CS-107", "CS & AI Block", 110, "Lecture Hall", True, True, True),
    Room("CS-119", "CS & AI Block", 70, "Seminar Room", True, True, True),
    Room("CS-204", "CS & AI Block", 50, "Lab", True, True, True),
    Room("AI-301", "CS & AI Block", 40, "Seminar Room", True, True, True),
    Room("AI-305", "CS & AI Block", 35, "Lab", True, True, True),
    # Management Wing (case-study & analytics rooms)
    Room("MG-101", "Management Wing", 120, "Lecture Hall", True, True, True),
    Room("MG-201", "Management Wing", 70, "Seminar Room", True, True, True),
    Room("MG-204", "Management Wing", 50, "Seminar Room", True, True, False),
    Room("MG-302", "Management Wing", 35, "Seminar Room", True, False, True),
]

DEFAULT_OVERRIDES: List[OverrideRule] = [
    OverrideRule(
        rule_id="OVR-01",
        day_idx=0,
        slot_idx=2,
        from_room="NR-111",
        to_room="NR-211",
        course_code="CS60050",
        enrollment=58,
        reason="Moved smaller elective out of 180-seat hall",
    ),
    OverrideRule(
        rule_id="OVR-02",
        day_idx=2,
        slot_idx=5,
        from_room="V-1",
        to_room=None,
        course_code="HS30074",
        enrollment=0,
        reason="Guest seminar cancelled — room freed for study",
    ),
    OverrideRule(
        rule_id="OVR-03",
        day_idx=3,
        slot_idx=1,
        from_room="CS-107",
        to_room="V-2",
        course_code="AI60004",
        enrollment=138,
        reason="Overflow enrollment moved to larger Vikramshila hall",
    ),
]

COURSE_POOL = [
    ("CS60050", 145),
    ("CS40003", 125),
    ("CS60057", 72),
    ("AI60004", 138),
    ("MA60012", 95),
    ("HS30074", 82),
    ("BM40002", 64),
    ("BM60015", 42),
    ("IM60031", 110),
    ("EP60020", 54),
    ("EC31004", 88),
    ("ME40012", 48),
    ("CS21003", 160),
    ("MA20104", 170),
    ("HS20001", 36),
    ("BM60022", 29),
    ("CS60045", 90),
    ("AI61002", 34),
]

# Realistic hourly occupancy pressure (peaks at 10:00–12:00 and 14:00–16:00)
SLOT_DEMAND_CURVE = [0.38, 0.66, 0.84, 0.86, 0.52, 0.78, 0.74, 0.50, 0.28]
DAY_DEMAND_MULT = [1.05, 1.02, 0.98, 1.00, 0.84]


def build_rooms_df() -> pd.DataFrame:
    return pd.DataFrame([r.__dict__ for r in ROOM_CATALOG])


def generate_semester_schedule(
    seed: int = 42, apply_overrides: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame, List[OverrideRule]]:
    """
    Generate a 5-day x 9-slot x 25-room campus timetable with realistic
    peak-hour congestion and intentional capacity mismatches for optimization.
    """
    rng = np.random.default_rng(seed)
    rooms_df = build_rooms_df()
    rows = []

    for day_idx, day_name in enumerate(DAYS):
        for slot_idx, hour in enumerate(HOURS):
            base_prob = min(
                0.93, SLOT_DEMAND_CURVE[slot_idx] * DAY_DEMAND_MULT[day_idx]
            )
            used_courses = set()
            for room in ROOM_CATALOG:
                occupied = rng.random() < base_prob
                course_code = None
                enrollment = 0

                if occupied:
                    # Pick a course; occasionally create realistic capacity mismatches
                    candidates = [c for c in COURSE_POOL if c[0] not in used_courses]
                    if not candidates:
                        candidates = COURSE_POOL
                    code, base_enroll = candidates[int(rng.integers(0, len(candidates)))]
                    used_courses.add(code)

                    # Keep enrollment feasible (<= capacity) while allowing under-filled large halls
                    jitter = int(rng.integers(-10, 12))
                    enrollment = max(18, min(room.capacity, base_enroll + jitter))
                    # Deliberately create some small classes in large halls (~20% of large hall slots)
                    if room.capacity >= 140 and rng.random() < 0.22:
                        enrollment = int(rng.integers(24, 52))
                    course_code = code

                rows.append(
                    {
                        "day_idx": day_idx,
                        "day": day_name,
                        "slot_idx": slot_idx,
                        "hour": hour,
                        "slot_label": f"{hour:02d}:00–{hour + 1:02d}:00",
                        "room_id": room.room_id,
                        "building": room.building,
                        "capacity": room.capacity,
                        "room_type": room.room_type,
                        "course_code": course_code,
                        "enrollment": enrollment,
                        "is_occupied": course_code is not None,
                    }
                )

    schedule_df = pd.DataFrame(rows)

    if apply_overrides:
        schedule_df = apply_override_rules(schedule_df, DEFAULT_OVERRIDES)

    return rooms_df, schedule_df, DEFAULT_OVERRIDES


def apply_override_rules(
    schedule_df: pd.DataFrame, overrides: List[OverrideRule]
) -> pd.DataFrame:
    """Apply manual problems.json-style overrides without mutating base generator logic."""
    df = schedule_df.copy()
    for rule in overrides:
        # Clear original room
        from_mask = (
            (df["day_idx"] == rule.day_idx)
            & (df["slot_idx"] == rule.slot_idx)
            & (df["room_id"] == rule.from_room)
        )
        df.loc[from_mask, ["course_code", "enrollment", "is_occupied"]] = [
            None,
            0,
            False,
        ]

        # Populate destination room if not a cancellation
        if rule.to_room is not None:
            to_mask = (
                (df["day_idx"] == rule.day_idx)
                & (df["slot_idx"] == rule.slot_idx)
                & (df["room_id"] == rule.to_room)
            )
            df.loc[to_mask, ["course_code", "enrollment", "is_occupied"]] = [
                rule.course_code,
                rule.enrollment,
                True,
            ]
    return df


def export_schedule_matrices(schedule_df: pd.DataFrame, output_dir: Path) -> None:
    """Export 5x9 occupancy and empty-room JSON matrices (classic timetable matrix schema)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    room_matrices: Dict[str, List[List[str]]] = {}
    empty_matrix: List[List[List[str]]] = [
        [[] for _ in range(len(HOURS))] for _ in range(len(DAYS))
    ]

    for room_id, grp in schedule_df.groupby("room_id"):
        mat = [["" for _ in range(len(HOURS))] for _ in range(len(DAYS))]
        for _, row in grp.iterrows():
            d, s = int(row["day_idx"]), int(row["slot_idx"])
            if row["is_occupied"]:
                mat[d][s] = str(row["course_code"])
            else:
                empty_matrix[d][s].append(str(room_id))
        room_matrices[str(room_id)] = mat

    (output_dir / "schedule_matrix.json").write_text(
        json.dumps(room_matrices, indent=2), encoding="utf-8"
    )
    (output_dir / "empty_rooms_matrix.json").write_text(
        json.dumps(empty_matrix, indent=2), encoding="utf-8"
    )
