from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

from src.analytics import compute_contiguous_free_hours
from src.data_pipeline import BUILDING_DISTANCES
from src.models import (
    ReallocationMove,
    ReallocationReport,
    RecommendationWeights,
)


def recommend_study_rooms(
    rooms_df: pd.DataFrame,
    schedule_df: pd.DataFrame,
    current_building: str,
    day_idx: int,
    slot_idx: int,
    min_free_hours: int = 1,
    require_ac: bool = False,
    require_projector: bool = False,
    require_power: bool = False,
    weights: RecommendationWeights = RecommendationWeights(),
) -> pd.DataFrame:
    """
    Rank currently free rooms using a normalized multi-criteria utility function:
      Score = w_d * (1 - norm_dist) + w_c * norm_contiguous
            + w_a * amenity_score + w_q * (1 - building_congestion)
    """
    w = weights.normalized()
    streaks = compute_contiguous_free_hours(schedule_df, day_idx, slot_idx)

    # Current building congestion at (day_idx, slot_idx)
    slot_df = schedule_df[
        (schedule_df["day_idx"] == day_idx) & (schedule_df["slot_idx"] == slot_idx)
    ]
    bldg_congestion: Dict[str, float] = (
        slot_df.groupby("building")["is_occupied"].mean().to_dict()
    )

    candidates = rooms_df.copy()
    candidates["free_hours"] = candidates["room_id"].map(streaks).fillna(0).astype(int)
    candidates = candidates[candidates["free_hours"] >= min_free_hours]

    if require_ac:
        candidates = candidates[candidates["has_ac"]]
    if require_projector:
        candidates = candidates[candidates["has_projector"]]
    if require_power:
        candidates = candidates[candidates["has_power_outlets"]]

    if candidates.empty:
        return candidates

    dist_map = BUILDING_DISTANCES.get(current_building, {})
    candidates["walk_min"] = candidates["building"].map(
        lambda b: dist_map.get(b, 5.0)
    )
    max_dist = max(candidates["walk_min"].max(), 1.0)
    max_streak = max(candidates["free_hours"].max(), 1.0)

    candidates["dist_score"] = 1.0 - (candidates["walk_min"] / max_dist)
    candidates["cont_score"] = candidates["free_hours"] / max_streak
    candidates["amenity_score"] = (
        candidates["has_ac"].astype(float)
        + candidates["has_projector"].astype(float)
        + candidates["has_power_outlets"].astype(float)
    ) / 3.0
    candidates["quiet_score"] = 1.0 - candidates["building"].map(
        lambda b: bldg_congestion.get(b, 0.5)
    )

    candidates["utility_score"] = (
        w.distance * candidates["dist_score"]
        + w.contiguous_hours * candidates["cont_score"]
        + w.amenities * candidates["amenity_score"]
        + w.quietness * candidates["quiet_score"]
    )
    candidates["utility_pct"] = (candidates["utility_score"] * 100).round(1)
    candidates["building_congestion_pct"] = (
        candidates["building"].map(lambda b: bldg_congestion.get(b, 0.5)) * 100
    ).round(1)

    return candidates.sort_values(
        ["utility_pct", "free_hours", "walk_min"], ascending=[False, False, True]
    )


def optimize_capacity_allocation(
    schedule_df: pd.DataFrame,
    min_seat_savings: int = 25,
    same_building_only: bool = False,
) -> Tuple[pd.DataFrame, ReallocationReport]:
    """
    Greedy Best-Fit Capacity Reallocation Optimizer:
    For each (day, slot), identifies under-filled large rooms and moves their
    classes into the tightest-fitting available smaller room that satisfies
    enrollment <= capacity, freeing large halls and reducing seat waste.
    """
    opt_df = schedule_df.copy()

    before_occ = opt_df[opt_df["is_occupied"]]
    before_fill = (
        (before_occ["enrollment"] / before_occ["capacity"]).mean() * 100
        if len(before_occ)
        else 0.0
    )

    moves: List[ReallocationMove] = []
    large_halls_freed = 0

    for (day_idx, slot_idx), grp in opt_df.groupby(["day_idx", "slot_idx"]):
        # Under-filled occupied rooms sorted by largest absolute seat waste first
        occ_rows = grp[grp["is_occupied"]].copy()
        occ_rows["waste"] = occ_rows["capacity"] - occ_rows["enrollment"]
        occ_rows = occ_rows[occ_rows["waste"] >= min_seat_savings].sort_values(
            "waste", ascending=False
        )

        # Available free rooms in this (day, slot)
        free_indices = list(grp[~grp["is_occupied"]].index)

        for occ_idx, occ_row in occ_rows.iterrows():
            enrollment = int(occ_row["enrollment"])
            old_cap = int(occ_row["capacity"])

            best_free_idx = None
            best_new_cap = old_cap

            for f_idx in free_indices:
                f_row = opt_df.loc[f_idx]
                if same_building_only and f_row["building"] != occ_row["building"]:
                    continue
                f_cap = int(f_row["capacity"])
                # Feasible and strictly tighter fit with meaningful waste reduction
                if enrollment <= f_cap and (old_cap - f_cap) >= min_seat_savings:
                    if f_cap < best_new_cap:
                        best_new_cap = f_cap
                        best_free_idx = f_idx

            if best_free_idx is not None:
                f_row = opt_df.loc[best_free_idx]
                saved = old_cap - best_new_cap

                # Execute swap in optimized timetable
                opt_df.loc[best_free_idx, ["course_code", "enrollment", "is_occupied"]] = [
                    occ_row["course_code"],
                    enrollment,
                    True,
                ]
                opt_df.loc[occ_idx, ["course_code", "enrollment", "is_occupied"]] = [
                    None,
                    0,
                    False,
                ]

                free_indices.remove(best_free_idx)
                free_indices.append(occ_idx)

                if old_cap >= 120:
                    large_halls_freed += 1

                moves.append(
                    ReallocationMove(
                        day=str(occ_row["day"]),
                        slot=str(occ_row["slot_label"]),
                        course_code=str(occ_row["course_code"]),
                        enrollment=enrollment,
                        old_room=str(occ_row["room_id"]),
                        old_capacity=old_cap,
                        new_room=str(f_row["room_id"]),
                        new_capacity=best_new_cap,
                        seat_waste_saved=saved,
                    )
                )

    after_occ = opt_df[opt_df["is_occupied"]]
    after_fill = (
        (after_occ["enrollment"] / after_occ["capacity"]).mean() * 100
        if len(after_occ)
        else 0.0
    )

    report = ReallocationReport(
        moves=moves,
        before_avg_fill_rate=round(before_fill, 1),
        after_avg_fill_rate=round(after_fill, 1),
        total_seat_waste_saved=sum(m.seat_waste_saved for m in moves),
        large_halls_freed=large_halls_freed,
    )
    return opt_df, report
