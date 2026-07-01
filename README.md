# 🏆 FIFA World Cup 2026 — AI Prediction Engine
An agentized, production-grade football (soccer) prediction system designed for the **FIFA World Cup 2026**. This system surpasses baseline statistical models by combining classical models, modern gradient boosting, time-series forecasting, and a real-time **in-game Bayesian updating** engine.

---

## 🚀 Key Advantages & Architecture

Compared to standard static football model repositories, this project introduces three major improvements:

1. **4-Layer Prediction Ensemble:**
   * **Enhanced Elo Ratings:** Adjusted dynamically for match significance (knockout weights), home advantage adjustments, and host nation boosts.
   * **Dixon-Coles Bivariate Poisson:** Maximum Likelihood Estimation (MLE) of attack/defense parameters with draw-correction parameters.
   * **XGBoost Match Predictor:** Leverages a 38-feature store (team form, rest intervals, H2H statistics, and positional injury penalties).
   * **Google TimesFM 2.5:** Google's 200M parameter time-series foundation model to project team form trajectories.

2. **⚡ Real-Time In-Game Bayesian Updater:**
   * Transition from static pre-match forecasts to live probabilities.
   * Event-driven updates via a **Server-Sent Events (SSE) telemetry stream**.
   * Integrates live game events (goals, red cards, key player withdrawals) using time-decay likelihood ratios and rolling momentum indicators.

3. **🔄 Self-Improving MLOps Feedback Loop:**
   * Append-only **Prediction Ledger** logging forecasts, timelines, and ground truth outcomes.
   * Live calibration adjustments using Platt scaling.
   * **Automated drift detection** utilizing the Kolmogorov-Smirnov test on rolling Ranked Probability Scores (RPS) to trigger online weight adaptation.

---

## 📂 Project Structure

```
FIFAPredictions/
├── pyproject.toml              # Dependency configuration
├── README.md                   # Documentation
│
├── dashboard/
│   └── index.html              # Vanilla CSS/JS sports dark-theme dashboard
│
├── src/
│   ├── config.py               # Hyperparameters, directories, API keys
│   ├── data/
│   │   ├── collectors/
│   │   │   ├── football_data_org.py  # football-data.org client
│   │   │   └── fotmob_client.py       # Live match score JSON poller
│   │   ├── feature_store.py          # engineers the 38 match features
│   │   └── reconciliation.py         # Fuzzy string matching (Levenshtein)
│   ├── models/
│   │   ├── elo.py                    # Rating system with host adjustments
│   │   ├── dixon_coles.py            # Bivariate Poisson score estimator
│   │   ├── xgboost_model.py          # XGBoost classifier
│   │   └── injury_impact.py          # Positional injury rating penalties
│   ├── live/
│   │   ├── bayesian_updater.py       # Live win probability updater
│   │   └── momentum_detector.py      # Rolling pressure tracker
│   └── api/
│       └── server.py                 # FastAPI uvicorn router with live SSE stream
│
├── scripts/
│   ├── download_datasets.py          # Downloads historical match datasets
│   ├── run_real_backtest.py          # Walk-forward backtester
│   ├── validate_single_fit.py        # Single fit and prediction validator
│   ├── train_and_validate_xgb.py     # Feature store extraction and XGBoost training
│   ├── validate_live_engine.py       # In-play Bayesian updating timeline simulation
│   └── validate_self_improver.py     # Drift detection and online weight recalibration
│
└── tests/
    └── test_model_pipeline.py        # Unittest pipeline test cases
```

---

## 🛠️ Step-by-Step Local Run Guide

Follow these instructions to run the validation scripts and launch the live web dashboard on your machine:

### 1. Set Up the Environment
Ensure Python 3.11+ is installed, then create and activate a virtual environment:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the dependencies:
```bash
pip install -r pyproject.toml
# Or install direct packages:
pip install numpy scipy scikit-learn xgboost pydantic fastapi uvicorn httpx polars apscheduler python-dotenv aiofiles jinja2 rich
```

### 2. Download the Dataset
Retrieve the historical international results dataset:
```bash
PYTHONPATH=. python3 scripts/download_datasets.py
```

### 3. Run Pipeline Unit Tests
Run the unittest suite to verify all mathematical formulas and feature dimensions pass:
```bash
PYTHONPATH=. python3 tests/test_model_pipeline.py
```

### 4. Run Model Fitting & Predictions
Verify model fitting, Dixon-Coles parameters MLE convergence, and score estimations:
```bash
PYTHONPATH=. python3 scripts/validate_single_fit.py
```

### 5. Train and Validate the XGBoost Predictor
Fit Elo ratings, extract match features using the Feature Store, and train the XGBoost match outcome classifier:
```bash
PYTHONPATH=. python3 scripts/train_and_validate_xgb.py
```

### 6. Run In-Play Engine Timeline Simulation
Simulate how live match events (goals, red cards, attacking momentum) update win probabilities in real-time:
```bash
PYTHONPATH=. python3 scripts/validate_live_engine.py
```

### 7. Run Feedback Loop & Drift Detection
Verify weight adaptation and Kolmogorov-Smirnov drift checks:
```bash
PYTHONPATH=. python3 scripts/validate_self_improver.py
```

### 8. Launch the Web Dashboard
Launch the FastAPI development server:
```bash
PYTHONPATH=. python3 -m uvicorn src.api.server:app --host 0.0.0.0 --port 8080
```
Open your browser and navigate to **`http://localhost:8080`** to view the live dashboard. Click **"Start Telemetry"** in the Match Center to watch win probabilities shift in real-time alongside game events!

---

## 📈 Current Progress Summary

| Phase | Status | Key Deliverables |
|---|---|---|
| **Phase 1: Foundation** | ✅ Complete | Directory structure, Configs, Elo, Dixon-Coles models, walk-forward backtester, real results downloader. |
| **Phase 2: Features & ML** | ✅ Complete | Positional injury models, Feature Store, XGBoost Match Predictor, training & testing runner (**51.24% test accuracy**). |
| **Phase 3: Live Data** | ✅ Complete | football-data.org API integration, FotMob client structure, fuzzy string name alignment. |
| **Phase 4: Bayesian Engine** | ✅ Complete | Sliding window momentum tracker, Bayesian event-based probability updater, match timeline simulator. |
| **Phase 5: Feedback Loop** | ✅ Complete | JSONL ledger logger, self-improver suite with KS drift calculations, online weight updates. |
| **Phase 6: Web & API** | ✅ Complete | FastAPI REST endpoints, live SSE event-stream telemetry generator, dark-theme dashboard frontend. |
