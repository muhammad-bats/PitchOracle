<div align="center">

# ⚽ PitchOracle
### Quantitative Football Match Forecaster & Predictive Simulation Engine

A machine learning and statistical forecasting platform predicting match outcomes, exact scoreline probability distributions, in-game match metrics, and secondary markets across Europe's top five domestic leagues and the UEFA Champions League.

### 🌐 **[Try PitchOracle Live → pitchoracle-ml.vercel.app](https://pitchoracle-ml.vercel.app/)**
*Explore upcoming marquee fixtures, run real-time match simulations, test "What-If" tactical scenarios, and inspect live league standings directly in your browser.*

[![Live Demo](https://img.shields.io/badge/Live_Demo-pitchoracle--ml.vercel.app-16a34a?style=flat&logo=vercel&logoColor=white)](https://pitchoracle-ml.vercel.app/)
[![Google Cloud Run](https://img.shields.io/badge/Backend-Google_Cloud_Run-4285F4?style=flat&logo=googlecloud&logoColor=white)](https://cloud.google.com/run)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-EB5424?style=flat&logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.4+-F7931E?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)

</div>

---

## 📌 Overview

Football outcomes are governed by low scoring rates, Poisson overdispersion, draw correlation, and non-stationary club form. **PitchOracle** tackles this with a hybrid modeling pipeline:

- **Zero-Leakage Feature Store**: Computes 28 strictly pre-match rolling features chronologically across 6,000+ historical matches.
- **Hybrid ML + Statistical Ensemble**: Blends **XGBoost** (40%), **Random Forest** (25%), and a **Dixon-Coles Bivariate Poisson** model (35%) with a **10,000-iteration Monte Carlo simulator**.
- **Live Data Ingestion**: Automatically synchronizes completed current-season matches from verified European match feeds (`football-data.co.uk`) and retrains on demand.
- **Production Cloud Architecture**: Frontend served via **Vercel** edge network, backed by a **FastAPI + ML** engine on **Google Cloud Run**.

---

## 🏆 Competitions Covered

| Competition | Code | Region | Active Clubs |
| :--- | :---: | :--- | :---: |
| **Premier League** | `PL` | England | 20 |
| **La Liga** | `PD` | Spain | 20 |
| **Bundesliga** | `BL1` | Germany | 18 |
| **Serie A** | `SA` | Italy | 20 |
| **Ligue 1** | `FL1` | France | 18 |
| **UEFA Champions League** | `CL` | Europe | 36 |

---

## ✨ Key Features

- **Match Center & Marquee Fixtures**: Searchable club selectors, upcoming marquee fixture drawer, calibrated 1X2 win/draw/loss probabilities with fair odds, and projected scorelines with decomposed expected goals ($xG_{\text{home}}, xG_{\text{away}}$).
- **Interactive 7×7 Scoreline Matrix**: Full `0-0` to `6-6` probability heatmap where clicking any scoreline opens a detailed breakdown of exact probability, implied decimal/American odds, and goal differential context.
- **10,000× Monte Carlo Match Dynamics**: Simulated possession, shots, shots on target, big chances, corners, fouls, cards, and a 15-minute goal arrival probability timeline.
- **Secondary Markets**: Derived Over/Under (1.5, 2.5, 3.5 goals) and Both Teams To Score (BTTS) probabilities.
- **Tactical Radar & Head-to-Head Ledger**: Five-axis club attribute comparison (attack, defense, possession, pressing, Elo momentum) alongside chronological H2H meeting history and dominance stats.
- **"What-If" Scenario Sandbox**: Interactive controls to shift match tempo, inject home/away form momentum, or neutralize home advantage for neutral-ground finals.
- **Live League Standings & Sync**: Full division tables (`P`, `W`, `D`, `L`, `GF`, `GA`, `GD`, `Pts`, `xG`, `xGA`, `Elo`, and 5-match rolling form) with automatic boot sync, promotion/relegation discovery, and one-click **Sync Data** retraining.

---

## 🧠 Modeling Methodology

```
Verified Match Feeds (football-data.co.uk) ─▶ Historical CSV DB (>6,000 matches)
                                                        │
                                                        ▼
                                      Chronological Feature Store (28 features)
                                         ┌──────────────┴──────────────┐
                                         ▼                             ▼
                            Tree Ensemble (XGBoost + RF)   Dixon-Coles Poisson + 10k Monte Carlo
                                         └──────────────┬──────────────┘
                                                        ▼
                                     Calibrated Meta-Ensemble ─▶ FastAPI ─▶ Web UI
```

### 1. Chronological Feature Engineering & Elo
When evaluating match $k$, the feature store strictly accesses matches $1, \dots, k-1$ (rolling 5/10-match PPG, goals, xG/xGA, venue-specific rates, shots, SOT, and H2H dominance). Club ratings update after every match via a goal-margin-weighted Elo formulation:

$$\Delta R = K \cdot \left(0.7 \ln(|GF - GA| + 1) + 0.65\right) \cdot (S - E)$$

where $K = 20.0$, $S \in \{1.0, 0.5, 0.0\}$ is the realized outcome, and $E$ is the logistic expected score adjusted for home advantage (+55 Elo points).

### 2. Tree-Based 1X2 Classifiers
- **XGBoost (`XGBClassifier`)**: `multi:softprob` objective modeling non-linear interactions across Elo differentials, momentum, and attacking/defensive matchups.
- **Random Forest (`RandomForestClassifier`)**: 260 bagged trees constraining variance on tight fixtures.

### 3. Dixon-Coles Bivariate Poisson & Monte Carlo Simulation
To correct standard independent Poisson models—which underpredict low-scoring draws ($0\text{--}0, 1\text{--}1$) and tight margins ($1\text{--}0, 0\text{--}1$)—PitchOracle applies the **Dixon & Coles (1997)** correlation adjustment with $\rho = -0.085$:

$$P(X=x, Y=y) = \tau_{\lambda_x, \lambda_y}(x, y) \cdot \frac{\lambda_x^x e^{-\lambda_x}}{x!} \cdot \frac{\lambda_y^y e^{-\lambda_y}}{y!}$$

$$\tau(x, y) = \begin{cases} 
1 - \lambda_x \lambda_y \rho & \text{if } x=0, y=0 \\ 
1 + \lambda_x \rho & \text{if } x=0, y=1 \\ 
1 + \lambda_y \rho & \text{if } x=1, y=0 \\ 
1 - \rho & \text{if } x=1, y=1 \\ 
1 & \text{otherwise} 
\end{cases}$$

Expected goal rates ($\lambda_x, \lambda_y$) then drive **10,000 Monte Carlo simulations** per fixture to produce calibrated exact scorelines, goal markets, and in-game match statistics.

---

## 🏗️ Tech Stack & API

| Layer | Stack |
| :--- | :--- |
| **Machine Learning** | `XGBoost`, `scikit-learn`, `SciPy`, `NumPy`, `Pandas` |
| **Backend & Cloud** | `FastAPI`, `Uvicorn`, `Pydantic v2` (Google Cloud Run) |
| **Frontend** | HTML5, CSS3, Vanilla ES6+ (Vercel Edge Network) |

**Core REST Endpoints:** `GET /api/health` · `GET /api/leagues` · `GET /api/teams` · `GET /api/fixtures` · `GET /api/standings/{league_code}` · `POST /api/predict` · `GET /api/model-metrics` · `POST /api/sync-data`

---

## ⚖️ Attribution

Match data sourced from [football-data.co.uk](https://www.football-data.co.uk/). Bivariate goal modeling grounded in Dixon & Coles (1997), *Modelling Association Football Scores and Inefficiencies in the Football Betting Market*.
