from src.analytics import (
    compute_campus_kpis,
    compute_contiguous_free_hours,
    compute_utilization_heatmap,
)
from src.data_pipeline import apply_override_rules, generate_semester_schedule
from src.forecaster import forecast_day_congestion, train_occupancy_forecaster
from src.models import DAYS, HOURS, OverrideRule
from src.optimizer import optimize_capacity_allocation, recommend_study_rooms


def test_heatmap_shape_and_bounds():
    _, schedule_df, _ = generate_semester_schedule(seed=42)
    heatmap = compute_utilization_heatmap(schedule_df)
    assert heatmap.shape == (len(DAYS), len(HOURS))
    assert (heatmap.values >= 0.0).all() and (heatmap.values <= 100.0).all()


def test_override_rule_frees_source_room():
    _, base_df, _ = generate_semester_schedule(seed=42, apply_overrides=False)
    rule = OverrideRule(
        rule_id="TEST-01",
        day_idx=0,
        slot_idx=0,
        from_room="NR-111",
        to_room=None,
        course_code="CS60050",
        enrollment=0,
        reason="Test cancellation",
    )
    updated = apply_override_rules(base_df, [rule])
    row = updated[
        (updated["day_idx"] == 0)
        & (updated["slot_idx"] == 0)
        & (updated["room_id"] == "NR-111")
    ].iloc[0]
    assert bool(row["is_occupied"]) is False
    assert int(row["enrollment"]) == 0


def test_contiguous_free_hours_non_negative():
    _, schedule_df, _ = generate_semester_schedule(seed=42)
    streaks = compute_contiguous_free_hours(schedule_df, day_idx=0, start_slot_idx=2)
    assert len(streaks) == 25
    assert all(0 <= v <= len(HOURS) - 2 for v in streaks.values())


def test_recommender_respects_amenity_filters():
    rooms_df, schedule_df, _ = generate_semester_schedule(seed=42)
    recs = recommend_study_rooms(
        rooms_df,
        schedule_df,
        current_building="Nalanda Complex",
        day_idx=0,
        slot_idx=8,
        min_free_hours=1,
        require_ac=True,
        require_power=True,
    )
    assert not recs.empty
    assert recs["has_ac"].all()
    assert recs["has_power_outlets"].all()


def test_reallocation_optimizer_improves_fill_rate_and_respects_capacity():
    _, schedule_df, _ = generate_semester_schedule(seed=42)
    opt_df, report = optimize_capacity_allocation(schedule_df, min_seat_savings=25)
    assert report.after_avg_fill_rate >= report.before_avg_fill_rate
    assert report.total_seat_waste_saved >= 0
    occ = opt_df[opt_df["is_occupied"]]
    assert (occ["enrollment"] <= occ["capacity"]).all()


def test_forecaster_achieves_reasonable_fit():
    _, schedule_df, _ = generate_semester_schedule(seed=42)
    res = train_occupancy_forecaster(schedule_df)
    assert res.r2 > 0.70
    assert res.mae_pct < 10.0
    fc = forecast_day_congestion(res, schedule_df, day_idx=1, is_exam_week=True)
    assert not fc.empty
    assert (fc["predicted_occupancy_pct"] >= 0.0).all()
    assert (fc["predicted_occupancy_pct"] <= 100.0).all()


def test_campus_kpis_keys():
    _, schedule_df, _ = generate_semester_schedule(seed=42)
    kpis = compute_campus_kpis(schedule_df)
    assert set(kpis.keys()) == {
        "room_occupancy_pct",
        "avg_seat_fill_pct",
        "wasted_seat_hours",
        "underutilized_halls",
    }
