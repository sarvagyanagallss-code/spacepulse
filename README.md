# SpacePulse — Campus Space Utilization, Optimization & Forecasting Engine

An end-to-end **Data Science, Operations Research, and Machine Learning** application for analyzing classroom utilization across campus complexes, recommending optimal free study spaces, reallocating under-filled lecture halls, and forecasting hourly building congestion.

## Architecture

```text
spacepulse/
├── app.py                   # 4-tab Streamlit interactive dashboard
├── src/
│   ├── models.py            # Dataclasses for rooms, overrides, weights & optimization reports
│   ├── data_pipeline.py     # 5x9x25 timetable generator, override layer & JSON matrix exporter
│   ├── analytics.py         # Occupancy heatmaps, seat-waste audit & contiguous free-slot engine
│   ├── optimizer.py         # Multi-criteria room recommender & greedy best-fit reallocation solver
│   └── forecaster.py        # Ridge Regression congestion forecaster with cyclical time encodings
├── tests/
│   └── test_core.py         # Pytest unit tests for analytics, overrides, optimizer & ML model
├── Dockerfile               # Containerized deployment (Python 3.12-slim)
└── requirements.txt
```

## Methodology

### 1. Multi-Criteria Room Recommendation
Candidate free rooms are ranked using a normalized weighted utility score:
$$\text{Utility}(r) = w_d (1 - \tilde{d}_r) + w_c \tilde{c}_r + w_a \tilde{a}_r + w_q (1 - \tilde{u}_r)$$
combining walking distance ($\tilde{d}_r$), consecutive free hours ($\tilde{c}_r$), amenity match ($\tilde{a}_r$), and local building congestion ($\tilde{u}_r$).

### 2. Greedy Best-Fit Capacity Reallocation (OR)
Identifies classes with high unused seat capacity (`capacity - enrollment >= threshold`) and reassigns them within the same time slot to the tightest-fitting available room satisfying `enrollment <= capacity`, maximizing average seat fill rate and freeing large lecture halls.

### 3. Congestion Forecasting (ML)
Trains a `scikit-learn` Ridge Regression pipeline over a 12-week building-hour panel using cyclical time features ($\sin/\cos$ hour and day encodings), one-hot building indicators, baseline schedule load, and exam-week demand shocks. Evaluates performance on a 20% holdout split using MAE and $R^2$.

## Run Locally & Test

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Run unit tests
pytest -v

# Launch dashboard
streamlit run app.py
```

## Run with Docker

```bash
docker build -t spacepulse .
docker run -p 8501:8501 spacepulse
```
