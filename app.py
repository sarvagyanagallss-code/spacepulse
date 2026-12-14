import pandas as pd
import plotly.express as px
import streamlit as st

from src.analytics import (
    compute_building_summary,
    compute_campus_kpis,
    compute_utilization_heatmap,
    detect_capacity_mismatches,
)
from src.data_pipeline import BUILDING_DISTANCES, generate_semester_schedule
from src.forecaster import forecast_day_congestion, train_occupancy_forecaster
from src.models import DAYS, HOUR_LABELS, RecommendationWeights
from src.optimizer import optimize_capacity_allocation, recommend_study_rooms

st.set_page_config(
    page_title="SpacePulse — Campus Space Analytics & Optimizer",
    layout="wide",
)


@st.cache_data
def load_schedule(apply_overrides: bool = True):
    return generate_semester_schedule(seed=42, apply_overrides=apply_overrides)


@st.cache_resource
def load_forecaster(apply_overrides: bool = True):
    _, sched, _ = generate_semester_schedule(seed=42, apply_overrides=apply_overrides)
    return train_occupancy_forecaster(sched)


st.title("SpacePulse: Campus Space Utilization & Optimization Engine")
st.caption(
    "Multi-criteria room recommendation, capacity-fit schedule optimization, and ML congestion forecasting."
)

# Sidebar global settings
st.sidebar.header("Simulation Controls")
apply_overrides = st.sidebar.toggle("Apply Manual Override Rules", value=True)
rooms_df, schedule_df, overrides = load_schedule(apply_overrides=apply_overrides)
kpis = compute_campus_kpis(schedule_df)

# Top KPI bar
k1, k2, k3, k4 = st.columns(4)
k1.metric("Room Occupancy Rate", f"{kpis['room_occupancy_pct']:.1f}%")
k2.metric("Avg Seat Fill Rate", f"{kpis['avg_seat_fill_pct']:.1f}%")
k3.metric("Wasted Seat-Hours / Wk", f"{kpis['wasted_seat_hours']:,}")
k4.metric("Under-Filled Large Halls", kpis["underutilized_halls"])

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "Smart Room Finder",
        "Utilization Heatmaps",
        "Capacity Reallocation (OR)",
        "ML Congestion Forecaster",
    ]
)

# --- TAB 1: Multi-Criteria Room Recommender ---
with tab1:
    st.subheader("Multi-Criteria Free Room Recommender")
    c1, c2, c3, c4 = st.columns(4)
    current_bldg = c1.selectbox("Your Current Building", list(BUILDING_DISTANCES.keys()))
    selected_day = c2.selectbox("Day", DAYS, index=0)
    selected_slot = c3.selectbox("Time Slot", HOUR_LABELS, index=2)
    min_hours = c4.slider("Min Consecutive Free Hours", 1, 4, 2)

    a1, a2, a3 = st.columns(3)
    req_ac = a1.checkbox("Require AC", value=True)
    req_proj = a2.checkbox("Require Projector", value=False)
    req_power = a3.checkbox("Require Power Outlets", value=True)

    with st.expander("Tune Multi-Criteria Scoring Weights"):
        w1, w2, w3, w4 = st.columns(4)
        w_dist = w1.slider("Walking Distance Weight", 0.0, 1.0, 0.30, 0.05)
        w_cont = w2.slider("Consecutive Free Time Weight", 0.0, 1.0, 0.30, 0.05)
        w_amen = w3.slider("Amenities Weight", 0.0, 1.0, 0.20, 0.05)
        w_quiet = w4.slider("Low Congestion Weight", 0.0, 1.0, 0.20, 0.05)

    day_idx = DAYS.index(selected_day)
    slot_idx = HOUR_LABELS.index(selected_slot)

    recs = recommend_study_rooms(
        rooms_df=rooms_df,
        schedule_df=schedule_df,
        current_building=current_bldg,
        day_idx=day_idx,
        slot_idx=slot_idx,
        min_free_hours=min_hours,
        require_ac=req_ac,
        require_projector=req_proj,
        require_power=req_power,
        weights=RecommendationWeights(w_dist, w_cont, w_amen, w_quiet),
    )

    if recs.empty:
        st.warning("No free rooms match all constraints for this slot. Try relaxing amenity filters or consecutive hours.")
    else:
        top = recs.iloc[0]
        st.success(
            f"Top Recommendation: **{top['room_id']}** ({top['building']}) — "
            f"**{top['utility_pct']:.1f}/100** score · {top['free_hours']}h free · {top['walk_min']:.1f} min walk"
        )
        display_cols = [
            "room_id",
            "building",
            "room_type",
            "capacity",
            "free_hours",
            "walk_min",
            "building_congestion_pct",
            "utility_pct",
        ]
        st.dataframe(
            recs[display_cols].rename(
                columns={
                    "room_id": "Room",
                    "building": "Building",
                    "room_type": "Type",
                    "capacity": "Seats",
                    "free_hours": "Consecutive Free (h)",
                    "walk_min": "Walk (min)",
                    "building_congestion_pct": "Bldg Congestion (%)",
                    "utility_pct": "Utility Score",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

# --- TAB 2: Utilization Heatmaps & Efficiency Audit ---
with tab2:
    st.subheader("Weekly Campus Occupancy Heatmap (5 Days × 9 Hourly Slots)")
    heatmap_df = compute_utilization_heatmap(schedule_df)
    fig_heat = px.imshow(
        heatmap_df,
        text_auto=".0f",
        aspect="auto",
        color_continuous_scale="YlOrRd",
        labels=dict(x="Time Slot", y="Day", color="Occupancy (%)"),
        title="Percentage of Classrooms Occupied Across Campus",
    )
    st.plotly_chart(fig_heat, use_container_width=True)

    col_l, col_r = st.columns(2)
    bldg_summary = compute_building_summary(schedule_df)

    with col_l:
        fig_bldg = px.bar(
            bldg_summary,
            x="building",
            y=["room_occupancy_pct", "avg_seat_fill_pct"],
            barmode="group",
            title="Room Occupancy vs. Seat Fill Rate by Building (%)",
            labels={"value": "Percentage (%)", "building": "Building", "variable": "Metric"},
        )
        st.plotly_chart(fig_bldg, use_container_width=True)

    with col_r:
        fig_waste = px.bar(
            bldg_summary.sort_values("total_wasted_seat_hours", ascending=False),
            x="building",
            y="total_wasted_seat_hours",
            color="building",
            title="Weekly Wasted Seat-Hours by Building",
            labels={"total_wasted_seat_hours": "Unused Seat-Hours", "building": "Building"},
        )
        fig_waste.update_layout(showlegend=False)
        st.plotly_chart(fig_waste, use_container_width=True)

    st.subheader("Top Capacity Mismatches (Large Halls Operating Under 45% Fill)")
    mismatches = detect_capacity_mismatches(schedule_df)
    st.dataframe(mismatches.head(15), use_container_width=True, hide_index=True)

# --- TAB 3: Greedy Best-Fit Reallocation Optimizer ---
with tab3:
    st.subheader("Operations Research: Capacity-Fit Schedule Reallocation")
    st.write(
        "Reassigns under-filled classes from oversized lecture halls into tighter-fitting free rooms "
        "within the same time slot without violating `enrollment <= capacity`."
    )

    o1, o2 = st.columns(2)
    min_savings = o1.slider("Minimum Seat Waste Saved per Move", 15, 80, 30, step=5)
    same_bldg = o2.checkbox("Restrict reallocations to the same building", value=False)

    opt_schedule, report = optimize_capacity_allocation(
        schedule_df, min_seat_savings=min_savings, same_building_only=same_bldg
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Reallocation Moves", len(report.moves))
    m2.metric(
        "Avg Seat Fill Rate",
        f"{report.after_avg_fill_rate:.1f}%",
        delta=f"{report.after_avg_fill_rate - report.before_avg_fill_rate:+.1f}%",
    )
    m3.metric("Seat-Hours Saved / Wk", f"{report.total_seat_waste_saved:,}")
    m4.metric("Large Halls Freed (≥120)", report.large_halls_freed)

    if report.moves:
        moves_df = pd.DataFrame([m.__dict__ for m in report.moves])
        st.dataframe(moves_df, use_container_width=True, hide_index=True)
        st.download_button(
            "Download Reallocation Plan (CSV)",
            data=moves_df.to_csv(index=False),
            file_name="spacepulse_reallocation_plan.csv",
            mime="text/csv",
        )
    else:
        st.info("No feasible moves found at the current minimum seat-savings threshold.")

# --- TAB 4: ML Congestion Forecaster & Overrides ---
with tab4:
    st.subheader("Ridge Regression Building Congestion Forecaster")
    model_res = load_forecaster(apply_overrides=apply_overrides)

    f1, f2, f3 = st.columns(3)
    f1.metric("Holdout MAE", f"{model_res.mae_pct:.2f}%")
    f2.metric("Holdout R² Score", f"{model_res.r2:.3f}")
    f3.metric("Training Panel Rows", f"{len(model_res.feature_df):,}")

    c_day, c_exam = st.columns(2)
    fc_day = c_day.selectbox("Forecast Day", DAYS, index=1, key="fc_day")
    exam_mode = c_exam.toggle("Simulate Exam-Week Demand Surge", value=False)

    fc_df = forecast_day_congestion(
        model_res, schedule_df, DAYS.index(fc_day), is_exam_week=exam_mode
    )
    fig_fc = px.line(
        fc_df,
        x="slot_label",
        y="predicted_occupancy_pct",
        color="building",
        markers=True,
        title=f"Predicted Hourly Building Congestion — {fc_day}"
        + (" (Exam Week)" if exam_mode else " (Regular Week)"),
        labels={
            "slot_label": "Time Slot",
            "predicted_occupancy_pct": "Predicted Occupancy (%)",
        },
    )
    fig_fc.update_yaxes(range=[0, 105])
    st.plotly_chart(fig_fc, use_container_width=True)

    st.subheader("Active Manual Override Layer")
    st.caption("Decoupled schedule corrections (room swaps / cancellations) applied on top of base timetables.")
    st.dataframe(
        pd.DataFrame([o.__dict__ for o in overrides]),
        use_container_width=True,
        hide_index=True,
    )
