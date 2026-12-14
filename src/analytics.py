from typing import Dict
import numpy as np
import pandas as pd

from src.models import DAYS, HOUR_LABELS, HOURS


def compute_utilization_heatmap(schedule_df: pd.DataFrame) -> pd.DataFrame:
    """Return a Day x Hour matrix of room occupancy percentage (0–100%)."""
    pivot = (
        schedule_df.pivot_table(
            index="day",
            columns="slot_label",
            values="is_occupied",
            aggfunc="mean",
        )
        * 100.0
    )
    return pivot.reindex(index=DAYS, columns=HOUR_LABELS).round(1)


def compute_building_summary(schedule_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate room occupancy rate, seat fill rate, and wasted seats per building."""
    occupied = schedule_df[schedule_df["is_occupied"]].copy()
    occupied["fill_rate"] = occupied["enrollment"] / occupied["capacity"]
    occupied["wasted_seats"] = np.maximum(0, occupied["capacity"] - occupied["enrollment"])

    occ_rate = (
        schedule_df.groupby("building", as_index=False)["is_occupied"]
        .mean()
        .rename(columns={"is_occupied": "room_occupancy_pct"})
    )
    occ_rate["room_occupancy_pct"] = (occ_rate["room_occupancy_pct"] * 100).round(1)

    seat_stats = (
        occupied.groupby("building", as_index=False)
        .agg(
            avg_seat_fill_pct=("fill_rate", lambda s: round(s.mean() * 100, 1)),
            total_wasted_seat_hours=("wasted_seats", "sum"),
            occupied_slots=("is_occupied", "count"),
        )
    )
    return occ_rate.merge(seat_stats, on="building", how="left").fillna(0)


def compute_contiguous_free_hours(
    schedule_df: pd.DataFrame, day_idx: int, start_slot_idx: int
) -> Dict[str, int]:
    """
    For each room, compute how many consecutive free slots are available
    starting from (day_idx, start_slot_idx).
    """
    day_df = schedule_df[schedule_df["day_idx"] == day_idx]
    free_streak: Dict[str, int] = {}

    for room_id, grp in day_df.groupby("room_id"):
        occ_by_slot = dict(zip(grp["slot_idx"], grp["is_occupied"]))
        streak = 0
        for s in range(start_slot_idx, len(HOURS)):
            if not occ_by_slot.get(s, True):
                streak += 1
            else:
                break
        free_streak[str(room_id)] = streak
    return free_streak


def detect_capacity_mismatches(
    schedule_df: pd.DataFrame, max_fill_threshold: float = 0.45
) -> pd.DataFrame:
    """Identify occupied lecture halls operating below the target seat fill threshold."""
    occ = schedule_df[schedule_df["is_occupied"]].copy()
    occ["fill_rate_pct"] = (occ["enrollment"] / occ["capacity"] * 100).round(1)
    occ["wasted_seats"] = np.maximum(0, occ["capacity"] - occ["enrollment"])

    mismatches = occ[
        (occ["capacity"] >= 100) & (occ["enrollment"] / occ["capacity"] <= max_fill_threshold)
    ].sort_values("wasted_seats", ascending=False)
    return mismatches[
        [
            "day",
            "slot_label",
            "building",
            "room_id",
            "course_code",
            "enrollment",
            "capacity",
            "fill_rate_pct",
            "wasted_seats",
        ]
    ]


def compute_campus_kpis(schedule_df: pd.DataFrame) -> Dict[str, float]:
    """Return high-level campus utilization KPIs."""
    total_slots = len(schedule_df)
    occ = schedule_df[schedule_df["is_occupied"]]
    room_occ_pct = (len(occ) / total_slots * 100) if total_slots else 0.0
    avg_fill_pct = (
        (occ["enrollment"] / occ["capacity"]).mean() * 100 if len(occ) else 0.0
    )
    wasted_seat_hours = int(np.maximum(0, occ["capacity"] - occ["enrollment"]).sum())
    underutilized_halls = int(
        ((occ["capacity"] >= 100) & (occ["enrollment"] / occ["capacity"] <= 0.45)).sum()
    )
    return {
        "room_occupancy_pct": round(room_occ_pct, 1),
        "avg_seat_fill_pct": round(avg_fill_pct, 1),
        "wasted_seat_hours": wasted_seat_hours,
        "underutilized_halls": underutilized_halls,
    }
