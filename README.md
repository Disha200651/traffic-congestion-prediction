# Meridian Flow · Traffic Congestion Prediction Lab

A full-stack traffic prediction application. It predicts **average speed** and a
**congestion tier** from time, weather, road context and recent sensor history.
It also shows how the models behave on **future weeks** and **roads they never
saw during training**.

The app has four working views:

* **Overview** — network speed, a live OpenStreetMap corridor map, the slowest
  corridors, weather impact and a model snapshot.
* **Map & Predictor** — pick a corridor or sample route, date, time, weather,
  horizon and incident scenario. Get a speed forecast, congestion badge, 90%
  interval, class probabilities, a 12-hour curve and a plain-English
  explanation.
* **Trends** — hour-of-day, day-of-week, weather, heatmap and corridor
  comparison views.
* **Model Lab** — Random Forest, XGBoost and three time-series approaches side
  by side, with confusion matrices, feature importance, residuals, data quality
  and seen/unseen-road and seen/unseen-time results.

---

## Quick start

### 1. Python environment

```bash
python -m venv .venv
# Windows Git Bash:
source .venv/Scripts/activate
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Data and models

```bash
# Downloads the real UCI I-94 dataset, calibrates the network,
# generates 30 weeks of hourly data, audits gaps and cleans the data.
python -m data.prepare

# Trains 5 model families for 1h, 3h and 6h horizons, runs the
# generalization experiments and writes all artifacts and figures.
python -m ml.train

# One-time: snap the 14 corridors to the street network with OSRM and
# cache the lines. The app only reads the cache at runtime.
python scripts/build_route_geometry.py
```

`python -m ml.train` takes about 6–9 minutes on a normal laptop, including the
rolling-origin folds and the rare-class experiments. The processed
data, trained models, metrics and figures are already included in this
repository, so you can start the API and UI immediately.

If the network is blocked, use the cached real file or the built-in defaults:

```bash
python -m data.prepare --skip-download
```

### 3. API

Port 8000 is used by another process on this machine, so the demo uses **8010**.

```bash
python -m uvicorn backend.main:app --reload --port 8010
```

Open <http://127.0.0.1:8010/docs> for the interactive API documentation.

### 4. Web app

```bash
cd frontend
npm install
npm run dev
```

Open <http://127.0.0.1:5173>. The Vite dev server proxies `/api` and
`/artifacts` to `127.0.0.1:8010`. If you use a different API port, update
`frontend/vite.config.ts`.

### 5. Docker

```bash
docker compose up --build
```

Open <http://localhost:8080>. The API is at <http://localhost:8010>. The
backend image includes the processed data and trained artifacts. Run
`python -m data.prepare` and `python -m ml.train` first if those folders are
empty.

---

## Dataset

### Real calibration data

The pipeline downloads the public **UCI Metro Interstate Traffic Volume**
dataset (I-94, 48,204 hourly observations, 2012–2018). It has traffic volume,
temperature, rain, snow, clouds and weather categories.

`data/calibrate.py` measures these patterns from the real data:

* weekday and weekend hourly demand shape;
* day-of-week and month seasonality;
* weather mix;
* weather demand multipliers, after removing the hour-of-day effect;
* temperature ranges by month;
* rain and snow intensity by weather state.

The result is saved to `data/processed/calibration.json` and rendered in
`ml/artifacts/figures/calibration.png`.

### Why is the road network simulated?

The real public dataset covers **one interstate segment**. It cannot test
unseen roads. PeMS needs credentials. So the app uses a **14-corridor simulated
network** whose demand, weather mix and seasonality are calibrated from the
real I-94 data. The app labels this clearly. The real observations are used to
shape the simulation; the 2026 traffic values are not real observations.

The network has interstate, expressway, arterial and urban roads, 30 weeks of
hourly observations and **70,560 rows**. Speed is derived with a transparent
BPR (Bureau of Public Roads) congestion function:

```text
speed = free_flow / (1 + alpha * (volume / capacity) ^ beta)
        * weather_factor
        * incident_factor
        * noise
```

The generator, road definitions and weather assumptions are in
`data/constants.py` and `data/generate.py`.

### Congestion tiers

The tiers are based on **speed divided by free-flow speed**:

| Tier | Speed / free-flow speed |
|---|---|
| Free Flow | ≥ 0.85 |
| Moderate | ≥ 0.65 |
| Heavy | ≥ 0.45 |
| Severe | < 0.45 |

The same thresholds are stored in `ml/artifacts/metrics.json`, used by the API,
shown in the UI and used to derive tiers for the time-series models.

### Missing observations

The generator injects realistic gaps so the audit is meaningful:

* 3–12 hour sensor outages per corridor;
* about 1.2% random speed and volume dropouts;
* about 1.5% missing weather rows;
* a small number of speed and volume glitches.

`data/audit.py` writes `data/processed/missingness.json` with missing counts by
column, road and hour, plus streak lengths. It also writes a cleaning report.

The cleaning rules are leak-free:

* Missing **speed is never imputed for training**. Rows with no observed target
  are dropped from that target.
* Weather is forward-filled within each road (max 6 hours), then filled with the
  road median, then the global median.
* A separate `speed_filled` column uses a short linear interpolation for charts
  only. Training never reads it.
* Lag features use past-only forward fill, then training-period fallback
  medians. Future values never enter a past feature.
* Outliers outside physical bounds are removed.

---

## ML pipeline

### Shared feature and inference code

`ml/features.py` is used by both training and the API. The API does not rebuild
feature logic by hand. It loads the saved feature schema and fallback medians,
then calls the same functions. This prevents training-serving skew.

### Features

* **Calendar:** hour, day of week, month, day of year, week of year, weekend,
  morning peak, evening peak, night, holiday.
* **Cyclical time:** sine and cosine for hour, day of week and day of year.
* **Weather:** temperature, rain, snow, clouds, precipitation flag, adverse
  weather flag, weather severity, weather category.
* **Road context:** road ID, road type, corridor, lanes, speed limit, free-flow
  speed, capacity, length.
* **Past-only lags:** speed at 1, 2, 3, 6, 12, 24, 48 and 168 hours before the
  latest observation; volume lags at 1, 2, 3, 24 and 168 hours.
* **Rolling:** speed mean and standard deviation over 3, 6 and 24 hours; volume
  mean over 24 hours; one-step and three-step speed deltas; lagged speed and
  volume ratios; lagged congestion tier; incident history.

The target speed is never a feature. For a horizon of `h`, every lag is shifted
by `h` inside each road group. Rolling windows are applied **after** the shift.
Changing a future value cannot change a feature at the target time. Tests in
`tests/test_features.py` check this directly.

### Splits and generalization

| Experiment | Train | Test | What it measures |
|---|---|---|---|
| Unseen time | First 70% of timestamps | Final 15% | Honest future forecast |
| Seen time | Random 70% of rows | Random 15% | Reference when nearby times were seen |
| Unseen roads · warm | 11 roads, first 70% | 3 held-out roads, final 15% | Spatial generalization with the road's own history |
| Unseen roads · cold | 11 roads, first 70% | 3 held-out roads, final 15%, no lags | Safe fallback when no sensor history exists |
| Rolling origin | Expanding window to each origin | Next block of 15% of timestamps | Stability over four future windows |

The held-out roads are **R03**, **R08** and **R12** (arterial, expressway and
interstate). The spatial models exclude `road_id` and `corridor`. Cold start
removes every lag and rolling value and fills it with the road-type median from
the training roads. The API also widens the interval and lowers confidence when
it has to use this fallback.

**Rolling-origin validation** trains on all data before each origin and tests
the next block. Four folds start after the first 40% of the timeline. Each fold
refits its fallback medians from its own training rows only, so no future value
touches fitting. The fold results are in `metrics.generalization.rolling`, the
`/api/metrics/rolling` endpoint and the Model Lab Generalization tab.

The 1h rolling mean MAE, its spread and the per-fold values are saved in
`ml/artifacts/metrics.json`. Compare them with the single chronological split in
the Results section: a stable rolling mean means the model is not tuned to one
lucky test slice.

### Models

* **Random Forest** — 160 trees, regressor and classifier.
* **XGBoost** — 350 trees, histogram method, regressor and classifier.
* **Harmonic Ridge (time series)** — Fourier terms for daily and weekly cycles,
  calendar, weather and road context; no lags.
* **AR-Lag Ridge (time series)** — standardised linear autoregression on the
  lag and rolling features.
* **Seasonal Naive** — the same hour last week.

All models are trained for **1h, 3h and 6h** horizons. The served models are
XGBoost (primary) and Random Forest (comparison). The time-series models are
evaluated in the Model Lab.

---

## Results

### 1-hour horizon (held-out final 15% of the timeline)

| Model | MAE (km/h) | RMSE | R² | F1 macro | F1 weighted |
|---|---:|---:|---:|---:|---:|
| AR-Lag Ridge (TS) | **2.525** | **3.282** | **0.9814** | **0.743** | **0.845** |
| Random Forest | 2.659 | 3.521 | 0.9786 | 0.639 | 0.835 |
| XGBoost (served) | 2.749 | 3.610 | 0.9775 | 0.631 | 0.806 |
| Harmonic Ridge (TS) | 3.470 | 4.518 | 0.9648 | 0.469 | 0.779 |
| Seasonal Naive | 5.389 | 7.525 | 0.9024 | 0.403 | 0.697 |

### Multi-horizon behaviour

| Model | 1h MAE | 3h MAE | 6h MAE |
|---|---:|---:|---:|
| XGBoost | 2.749 | **2.813** | **2.872** |
| Random Forest | 2.659 | 2.908 | 3.095 |
| AR-Lag Ridge | **2.525** | 3.595 | 3.152 |
| Harmonic Ridge | 3.470 | 3.470 | 3.470 |
| Seasonal Naive | 5.389 | 5.389 | 5.389 |

The AR-Lag Ridge is the best 1-hour model, but it degrades as the horizon grows.
XGBoost wins or ties at 3h and 6h by MAE and provides class probabilities, so it
is the served model. The UI lets the user switch to Random Forest.

The API stores the served-model rationale in
`metrics.served_model_rationale`. It compares XGBoost and AR-Lag Ridge by MAE at
each horizon and lists the reasons: horizon stability, the congestion classifier
and support for cold start. The Model Lab shows the same table and text.

### Rolling-origin validation (1h)

Each fold trains on all data before its origin and tests the next block.

| Fold | Test rows | MAE (km/h) | F1 macro | Severe support | Severe recall |
|---|---:|---:|---:|---:|---:|
| 1 | 10,350 | 2.224 | 0.590 | 5 | 0.400 |
| 2 | 10,426 | 2.225 | 0.730 | 16 | 0.625 |
| 3 | 10,376 | 2.215 | 0.681 | 13 | 0.000 |
| 4 | 10,372 | 2.227 | 0.743 | 9 | 0.556 |
| **Mean ± std** | — | **2.223 ± 0.006** | 0.686 ± 0.069 | — | 0.318 ± 0.279 |

Mean R² is 0.9854. The speed error is stable across the four future
windows. The tier scores are not: Severe support per fold ranges from 5 to 16
rows, so one fold can miss every Severe case. That is the honest picture of a
rare class.

### Seen vs unseen

| Test | XGBoost MAE | Change vs seen time |
|---|---:|---:|
| Seen time (random split) | 2.157 | — |
| Unseen time (future 15%) | 2.749 | +27.4% |
| Unseen roads · warm history | 3.816 | +76.9% |
| Unseen roads · cold start | 5.193 | +140.7% |

The cold-start row is the honest warning. Recent sensor history is valuable. A
new road with no history can still be predicted from road type, lanes, capacity
and free-flow speed, but the error is roughly 5.2 km/h instead of 2.7 km/h.

### What drives the prediction

Top grouped XGBoost features on the test set:

| Feature | Relative importance |
|---|---:|
| `lanes` | 0.483 |
| `speed_lag_1` | 0.339 |
| `speed_limit` | 0.107 |
| `speed_roll_mean_3` | 0.014 |
| `free_flow_speed` | 0.008 |
| `speed_lag_168` | 0.008 |
| `weather_severity` | 0.005 |
| `weather_main` | 0.004 |

Road geometry and the most recent speed dominate. Weather is a smaller driver
in this network, but the weather views still show a clear ordering: snow, fog
and thunderstorms are slower than clear and cloudy conditions. The generator's
weather effect is modest compared with the road capacity and demand effect.

### Rare-class warning

The test window has very few **Severe** rows. Severe means speed below 45% of
free-flow speed, so it is rare by construction. XGBoost recall for Severe is low
and its support is printed next to every per-class score. The model is reliable
for Free Flow, Moderate and Heavy. The UI shows class probabilities, an interval
and a confidence label, and it tells the user when the classifier and the speed
tier disagree.

The test window has 9 Severe rows out of 10,344 (0.09%). The validation window
has 13. Training runs two rare-class experiments:

* **Class weights.** A second XGBoost classifier uses balanced sample weights
  computed from training rows only. It is scored on the validation window. In
  this run the weights did **not** help: Severe recall fell from 0.231 to 0.077
  and macro F1 fell from 0.684 to 0.621. The result is saved in
  `metrics.generalization.class_imbalance`.
* **Threshold tuning.** A grid tuned the Heavy and Severe speed-ratio cutoffs on
  the validation window. The best pair was Heavy 0.48 and Severe 0.28, with
  validation macro F1 0.751 against 0.732 for the default cutoffs. On the test
  window the tuned pair scored 0.733 against 0.720. The full result is in
  `metrics.generalization.threshold_tuning`.

The served model keeps the documented thresholds (85% / 65% / 45% of free-flow
speed) and the default classifier. The tuned cutoffs are an experiment, so the
API, the map and the Model Lab always agree.

---

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Model and dataset status |
| GET | `/api/roads` | Corridor metadata and latest status |
| GET | `/api/corridors` | Corridors with map paths, latest status and sample routes |
| GET | `/api/analytics` | One payload with overview, status, roads, hourly, daily, weather, heatmap, calibration and figures |
| GET | `/api/roads/{road_id}` | One corridor with hourly/daily/weather/heatmap views |
| POST | `/api/predict` | Speed, tier, interval, probabilities, explanation and 12h curve |
| GET | `/api/analytics/overview` | Network summary |
| GET | `/api/analytics/hourly?road_id=all` | Hour-of-day profile |
| GET | `/api/analytics/daily?road_id=all` | Day-of-week profile |
| GET | `/api/analytics/weather?road_id=all` | Weather impact |
| GET | `/api/analytics/heatmap?road_id=all` | 7 × 24 average speed grid |
| GET | `/api/analytics/timeseries?road_id=all&days=14` | Time series |
| GET | `/api/analytics/calibration` | Real vs simulated demand shape |
| GET | `/api/metrics` | All model, split and per-road metrics |
| GET | `/api/metrics/generalization` | Seen/unseen-road, seen/unseen-time and rolling-origin results |
| GET | `/api/metrics/rolling` | Rolling-origin folds, class-weight and threshold experiments |
| POST | `/api/routes/estimate` | Route distance, average speed, congestion tier and duration from its segments |
| GET | `/api/weather/live` | Optional live Hubballi weather (Open-Meteo, cached 10 minutes) |
| GET | `/api/geometry` | Cached street-following geometry summary |
| GET | `/api/metrics/confusion` | Confusion matrix for one model |
| GET | `/api/model-info` | Dataset, calibration, training and figure metadata |
| GET | `/api/missingness` | Missingness audit |
| GET | `/api/cleaning` | Cleaning report |

Example:

```bash
curl -X POST http://127.0.0.1:8010/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "road_id": "R01",
    "target_time": "2026-12-09T17:00:00",
    "weather": "Rain",
    "horizon": 1,
    "incident": false,
    "model": "xgboost"
  }'
```

The API accepts any target time after the dataset start. If the target time is
after the last observation, it uses the latest history and marks the result
`extrapolated: true`. If a road has no recent history, it marks `cold_start:
true`, uses road-type medians, widens the interval and lowers confidence.

Example route estimate:

```bash
curl -X POST http://127.0.0.1:8010/api/routes/estimate \
  -H "Content-Type: application/json" \
  -d '{
    "route_id": "station-navanagar",
    "target_time": "2026-12-09T17:00:00",
    "weather": "Clear",
    "horizon": 1
  }'
```

The response has one leg per corridor, a segment list and route totals:
`distance_km`, `duration_min`, `avg_speed`, `speed_ratio` and
`congestion_level`. The duration of each segment is segment distance divided by
the predicted speed of its corridor. The total is the sum of the segments.

---

## Map geometry and route durations

The map uses street-following lines, not straight chords. Run
`python scripts/build_route_geometry.py` once to send the checked waypoints in
`data/constants.py` to OSRM. OSRM snaps each corridor to the OpenStreetMap
street network and returns a dense `[lat, lon]` line. The result is cached in
`data/route_geometry_cache.json` and `data/route_geometry.geojson`.

At runtime the API only reads the cache. A page render makes no routing call.
If a corridor is missing from the cache, or OSRM was offline when the cache was
built, `ROAD_PATHS` is used as the local fallback. One corridor in the current
cache uses that fallback, because its short line triggers a one-way detour.

Each cached line is split into 2–6 segments. Segment distances share the
modelled corridor length, so a route total matches the distance the prediction
model uses. The map tooltip shows the leg distance, predicted speed, duration
and segment count.

### Corridor check against OpenStreetMap

Every corridor was checked against its OpenStreetMap road name. The waypoints
now sit on the real street, and OSRM follows the main road instead of side
lanes:

| Corridor | Real road in Hubballi |
|---|---|
| R01 | Pune Bangalore Road (Hubli–Dharwad Road), Unkal Cross northwards |
| R02 | Gokul Road / Airport Road, eastern stretch |
| R03 | Pune Bangalore Road (Chhatrapati Shivaji Maharaj Road, alt name Hubballi–Pune Road) from Hosur Cross past KLE Technological University to Unkal Cross |
| R04 | Station Road, Ganeshpeth |
| R05 | Sir Siddappa Kambli Road (alt name Lamington Road) |
| R06 | Navanagar Main Road |
| R07 | Unkal Cross to Lingaraj Nagar Road along Unkal Lake |
| R08 | Gadag Road (the Kusugal road), east of Keshwapur Circle |
| R09 | G M Navale Road, by Sirur Park |
| R10 | Gadag Road at Keshwapur Circle |
| R11 | Unnamed OSM streets through Deshpande Nagar |
| R12 | Hubli–Dharwad Bypass at Tarihal |
| R13 | Gokul Road / Airport Road, airport stretch |
| R14 | Pune Bangalore Road through Old Hubli |

R03 used to sit on Solapur Road, near Keshwapur Circle. It now runs from Hosur
Cross (15.3539, 75.1312) along the Vidyanagar stretch to Unkal Cross
(15.3728, 75.1172). An OSRM step audit shows 65% of the line on Pune Bangalore
Road and 31% on Sir M Vishweshwarayya Marg, which is the same Vidyanagar
carriageway. R11 is the only corridor with no named OSM road; it follows the
residential streets by the Deshpande Nagar park.

---

## Data modes

The UI labels every number with its source:

| Badge | Meaning |
|---|---|
| **Simulated / Calibrated** | 70,560 hourly rows across 14 Hubballi corridors, generated with a BPR speed model and calibrated on the real UCI I-94 demand shape |
| **Model forecast** | A model prediction for a chosen time, horizon and scenario |
| **Live weather** | Optional current weather for Hubballi from Open-Meteo. Weather only |

There are **no live road sensors and no live GPS feeds**. Speeds, volumes and
congestion tiers are always simulated or predicted. Enable **Live weather
(Hubballi)** in the scenario builder to fill the weather fields from the current
reading. The backend caches the reading for ten minutes. If Open-Meteo is
unreachable, the last cached reading is served and marked stale. With no cache,
a preset value is used and the UI shows a warning.

---

## Project structure

```text
.
├── data/
│   ├── raw/                     # real UCI I-94 download
│   ├── processed/               # raw and clean CSV, calibration, audits
│   ├── route_geometry_cache.json # cached street-following corridor lines
│   ├── route_geometry.geojson   # the same lines as a GeoJSON file
│   ├── constants.py             # roads, weather, tiers, holidays
│   ├── download_real.py         # real dataset download
│   ├── calibrate.py            # real-data calibration
│   ├── generate.py             # 14-road simulated network
│   ├── audit.py                # missingness audit and cleaning
│   └── prepare.py              # one-command data setup
├── ml/
│   ├── features.py             # shared feature engineering
│   ├── train.py                # models, metrics, generalization
│   ├── analytics.py            # dashboard payload
│   ├── plots.py                # saved PNG figures
│   └── artifacts/
│       ├── models/             # joblib models
│       ├── figures/            # 10 saved charts
│       ├── metrics.json
│       ├── analytics.json
│       └── schema_h*.json
├── backend/
│   ├── main.py                 # FastAPI routes and static files
│   ├── inference.py            # model loading, prediction, explanations
│   ├── geometry.py             # cached street geometry and segment maths
│   ├── weather.py              # optional live Hubballi weather with cache
│   └── schemas.py              # request validation
├── frontend/
│   ├── src/pages/              # Overview, Predictor, Trends, Model Lab
│   ├── src/components/         # map, cards and UI primitives
│   ├── src/styles.css          # design system
│   └── ...
├── scripts/
│   └── build_route_geometry.py # one-time OSRM geometry fetch and cache
├── tests/
│   ├── test_features.py        # leakage and feature correctness
│   └── test_api.py             # API smoke tests
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## Verification

| Check | Result |
|---|---|
| Data preparation | 70,560 rows, 14 roads, 30 weeks, 1.72% missing speed before cleaning |
| Training | 91 features, 5 model families × 3 horizons, 4 rolling folds each, 10 figures, ~412s |
| Geometry cache | 13 of 14 corridors snapped by OSRM, 1 local fallback, 0 runtime routing calls |
| Tests | `pytest -q` → **20 passed** |
| Frontend build | `npm run build` → TypeScript and Vite build pass |
| API smoke tests | health, roads, corridors, predict (1h and 6h), route estimate, rolling metrics, live weather, geometry, metrics, analytics summary, invalid inputs |
| Model reload | API loads the feature schema and models once at startup |
| UI review | Overview, Predictor, Trends and Model Lab opened in Chromium; all data requests returned 200 and no runtime errors appeared (only React Router v7 future-flag warnings) |
| Route UI check | Route pill selected → 39.4 km, 29.3 min, 80.7 km/h average, Free Flow, 3 legs and 8 segments; leg durations add up |
| Live weather UI check | Toggle on → 30 °C / Clouds from Open-Meteo, weather fields locked, result shows the Live weather chip and badge |
| Scenario checks | Default Clear, Rain, 6h Random Forest and incident scenarios returned a speed, tier, interval and explanation |

The API ran on port 8010 and the UI on port 5173. The UI was reviewed at
desktop width only. It was not tested on a physical phone; the layout uses
responsive breakpoints at 980, 760 and 520 px. Screenshots are in `docs/`.

---

## Limitations

* The **road network is simulated**. The real UCI I-94 data calibrates the
  demand shape and weather mix, but the 2026 observations are not real.
* Speed is derived with a BPR function. It is not measured loop-detector speed.
* The **Severe** class is rare (9 test rows). Treat Severe probabilities with
  caution.
* Incidents are a user scenario toggle. The model does not forecast when an
  incident will start.
* The app uses a saved 30-week window, not a live traffic feed. The latest
  observation is 9 Dec 2026. No live sensor or GPS data is used.
* Weather is a category plus temperature and defaults. The optional Live
  weather toggle adds a current reading only. There is no weather forecast feed
  and no road-weather fusion.
* The map lines follow OpenStreetMap streets, but the corridor lengths and
  speeds are modelled. The lines are not a survey of lane geometry.
* R11 (Deshpande Nagar) has no named road in OpenStreetMap. Its line follows the
  residential streets next to the Deshpande Nagar park so the corridor sits in
  the right place, but it is not an arterial road.
* Rolling-origin validation uses four folds at each horizon. More folds would
  give a tighter estimate, at more training time.
* Hyperparameters are fixed, not tuned with a search. Only the rare-class
  thresholds and class weights are tested.
* The frontend bundle is about 708 KB. Code splitting would reduce it.
* The real data covers one interstate segment from 2012–2018. Its use here is a
  shape and weather transfer, not a spatial transfer.

---

## Reproduce from scratch

```bash
# 1. Data
python -m data.prepare --force-download

# 2. Models and figures
python -m ml.train

# 3. Tests
python -m pytest -q

# 4. API
python -m uvicorn backend.main:app --reload --port 8010

# 5. UI (new terminal)
cd frontend
npm install
npm run dev
```

To reset the generated artifacts, delete `data/processed`, `ml/artifacts/models`
and `ml/artifacts/figures`, then run steps 1 and 2 again. Keep
`data/raw/Metro_Interstate_Traffic_Volume.csv.gz` to avoid a new download.
