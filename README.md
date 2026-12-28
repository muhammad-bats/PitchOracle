<div align="center">

# ⚽ PitchOracle
### Quantitative Football Match Forecasting & Monte Carlo Simulation Engine

A production machine learning and statistical modeling system forecasting match outcomes, exact scoreline probability distributions, in-game match metrics, and derivative markets across Europe's top five domestic leagues and the UEFA Champions League.

### 🌐 **[Try PitchOracle Live → pitchoracle-ml.vercel.app](https://pitchoracle-ml.vercel.app/)**
*Select any European clash, inspect every cell of the 7×7 scoreline matrix, stress-test tactical "What-If" scenarios, and explore live league tables directly in your browser.*

[![Live App](https://img.shields.io/badge/Live_App-pitchoracle--ml.vercel.app-15803d?style=flat&logo=vercel&logoColor=white)](https://pitchoracle-ml.vercel.app/)
[![Backend](https://img.shields.io/badge/Backend-FastAPI_%C2%B7_Cloud_Run-2563eb?style=flat&logo=googlecloud&logoColor=white)](https://cloud.google.com/run)
[![Ensemble](https://img.shields.io/badge/Ensemble-XGBoost_%C2%B7_RF_%C2%B7_Dixon--Coles-0f172a?style=flat&logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io/)
[![Simulation](https://img.shields.io/badge/Simulation-10%2C000%C3%97_Monte_Carlo-0f766e?style=flat&logo=python&logoColor=white)](https://www.python.org/)

<br />

<a href="https://pitchoracle-ml.vercel.app/">
  <img src="docs/assets/hero-match-center.png" alt="PitchOracle Match Center — Live Match Forecast & 1X2 Probability Distribution" width="100%" />
</a>

</div>

---

## 📊 Performance & Scale at a Glance

| Historical Dataset | Feature Pipeline | Out-of-Time Validation *(1,123 holdout matches)* | Runtime Performance |
| :---: | :---: | :---: | :---: |
| **6,416** real matches<br/>**6** competitions · **4** seasons | **28** pre-match features<br/>Strict chronological ordering | **0.9966** Ensemble Log Loss<br/>**0.2072** Ranked Probability Score | **17 ms** median inference<br/>**10,000** Monte Carlo runs / query |

> **Competitions Covered:** Premier League (`PL`, 20 clubs) · La Liga (`PD`, 20) · Bundesliga (`BL1`, 18) · Serie A (`SA`, 20) · Ligue 1 (`FL1`, 18) · UEFA Champions League (`CL`, 36)

---

## How it works

<p align="center">
  <img src="docs/assets/how-it-works.svg" alt="How PitchOracle works: Match feeds flow into a 28-feature chronological store, an XGBoost and Random Forest ensemble, a Dixon-Coles 7x7 scoreline matrix with 10,000 Monte Carlo runs, and the live interactive forecast." width="100%" />
</p>

Completed European match records stream into a strictly chronological feature store that updates club Elo, rolling expected goals, venue splits, and head-to-head dominance prior to every kickoff. Boosted trees and random forests calibrate three-way outcome probabilities, which blend with a Dixon-Coles bivariate Poisson model and 10,000 Monte Carlo simulations to produce exact scorelines, goal markets, and full match statistics.

---

## ✨ Interactive Capabilities

<table>
  <tr>
    <td width="50%" align="center">
      <a href="https://pitchoracle-ml.vercel.app/">
        <img src="docs/assets/matrix-and-consensus.png" alt="Interactive 7x7 Exact Scoreline Matrix with Statistical Pop-up and Model Consensus" width="100%" />
      </a>
      <sub><strong>Interactive 7×7 Scoreline Matrix &amp; Sub-Model Consensus</strong><br/>Click any scoreline for exact probability, raw Poisson comparison, fair odds, and simulation frequency.</sub>
    </td>
    <td width="50%" align="center">
      <a href="https://pitchoracle-ml.vercel.app/">
        <img src="docs/assets/league-standings.png" alt="Live European League Standings with xG, Elo, and Rolling Form" width="100%" />
      </a>
      <sub><strong>Real-Time League Standings &amp; Form Ledger</strong><br/>Full division tables with xG, xGA, dynamic club Elo, 5-match form badges, and one-click fixture forecasting.</sub>
    </td>
  </tr>
</table>

- **Match Center & Marquee Fixtures**: Searchable club pickers, overlay marquee fixture drawer across all 6 competitions, calibrated `1X2` probabilities with fair odds, and projected scorelines paired with decomposed expected goals ($xG_{\text{home}}, xG_{\text{away}}$).
- **7×7 Exact Scoreline Matrix (`0–0` to `6–6`)**: Full joint probability heatmap where every cell opens a detailed statistical popover showing Ensemble Probability, independent Poisson baseline, Fair Odds, rank out of 49 outcomes, and simulated hit counts across 10,000 runs.
- **Simulated Match Dynamics & Goal Timing**: Monte Carlo projections for possession, total shots, shots on target, big chances, corners, pass accuracy, fouls, cards, and 15-minute goal arrival windows (`0'–15'` through `76'–90+'`).
- **Derivative Markets, Tactical Radar & H2H**: Over/Under (`1.5`, `2.5`, `3.5`), Both Teams To Score (`BTTS`), Double Chance (`1X`, `X2`), six-axis club attribute radar, explainable pre-match forecast drivers, and historical head-to-head records.
- **"What-If" Scenario Sandbox**: Real-time sliders to shift home/away form momentum, increase or dampen tactical tempo, or strip home-ground advantage for neutral-venue knockouts and finals.
- **Autonomous Live Sync**: Concurrent ingestion of current-season domestic match feeds from `football-data.co.uk` with automatic promotion/relegation club discovery, non-blocking boot refresh, and on-demand **Sync Data** retraining.

---

## 🧠 Quantitative & Statistical Methodology

### 1. Zero-Leakage Chronological Feature Store & Dynamic Elo
To prevent lookahead bias, match $k$ is evaluated strictly from historical matches $1, \dots, k-1$ across 28 engineered features (rolling 5- and 10-match PPG, goals, xG/xGA, venue-specific home/away rates, shots, SOT, Elo momentum, and H2H dominance). Club Elo updates after every completed fixture via a goal-margin-weighted formulation:

$$\Delta R = K \cdot \left(0.7 \ln(|GF - GA| + 1) + 0.65\right) \cdot (S - E)$$

where $K = 20.0$, $S \in \{1.0, 0.5, 0.0\}$ is the realized result, and $E$ is the logistic expected score adjusted for home advantage (+55 Elo points). In out-of-time feature attribution, **Club Elo Differential (16.2%)**, **Home/Away Elo (13.1%)**, **Rolling L5 xG/xGA (13.5%)**, and **H2H Dominance (8.3%)** carry the highest predictive weight.

### 2. Out-of-Time Validated Meta-Ensemble
Models train on the earliest 82% of chronological fixtures (`5,113` matches) and validate strictly on the most recent 18% (`1,123` unseen future matches), with a 180-match burn-in period:

| Model Component | Weight | Out-of-Time Log Loss | Role in Ensemble |
| :--- | :---: | :---: | :--- |
| **XGBoost (`XGBClassifier`)** | `40%` | `1.0014` | Non-linear feature interactions via `multi:softprob` |
| **Random Forest (260 trees)** | `25%` | `0.9976` | Variance reduction across evenly matched fixtures |
| **Dixon-Coles Bivariate Poisson** | `35%` | — | Parametric goal-scoring rates & joint scoreline geometry |
| **Calibrated Meta-Ensemble** | **`100%`** | **`0.9966`** *(RPS `0.2072`)* | Outperforms standalone tree models on proper scoring rules |

### 3. Dixon-Coles Bivariate Poisson & 10,000× Monte Carlo Simulation
Independent Poisson models underestimate low-scoring draws ($0\text{--}0, 1\text{--}1$) and narrow victories ($1\text{--}0, 0\text{--}1$). PitchOracle applies the **Dixon & Coles (1997)** correlation adjustment ($\rho = -0.085$) over expected goal rates ($\lambda_x, \lambda_y$) normalized against each league's empirical xG baseline:

$$P(X=x, Y=y) = \tau_{\lambda_x, \lambda_y}(x, y) \cdot \frac{\lambda_x^x e^{-\lambda_x}}{x!} \cdot \frac{\lambda_y^y e^{-\lambda_y}}{y!}$$

$$\tau(x, y) = \begin{cases} 
1 - \lambda_x \lambda_y \rho & \text{if } x=0, y=0 \\ 
1 + \lambda_x \rho & \text{if } x=0, y=1 \\ 
1 + \lambda_y \rho & \text{if } x=1, y=0 \\ 
1 - \rho & \text{if } x=1, y=1 \\ 
1 & \text{otherwise} 
\end{cases}$$

Calibrated goal rates align smoothly with the meta-ensemble's outcome balance (using bounded diagonal calibration to prevent artificial `1–1` draw inflation in lopsided fixtures) and drive **10,000 vectorized Monte Carlo runs** per request.

---

## 🏗️ Production Systems Architecture

| Layer | Technology | Engineering Responsibility |
| :--- | :--- | :--- |
| **ML & Simulation** | `XGBoost` · `scikit-learn` · `SciPy` · `NumPy` · `Pandas` | 28-feature chronological store, dual tree classifiers, vectorized Dixon-Coles matrix, 10k Monte Carlo engine |
| **Backend & Cloud** | `FastAPI` · `Uvicorn` · `Pydantic v2` · **Google Cloud Run** | Async REST API, non-blocking background boot sync (`lifespan`), parallel `ThreadPoolExecutor` feed ingestion, SHA-256 `.joblib` model cache, thread-safe in-memory response caching |
| **Edge Frontend** | HTML5 · CSS3 · Vanilla ES6+ · **Vercel** | Zero-framework fast client, dynamic club color normalization, interactive SVG radar & matrix modals, edge-level `/api/*` reverse proxy eliminating CORS preflight overhead |

**REST API Surface:** `GET /api/health` · `GET /api/leagues` · `GET /api/teams` · `GET /api/fixtures` · `GET /api/standings/{league_code}` · `POST /api/predict` · `GET /api/model-metrics` · `POST /api/sync-data`

---

## ⚖️ Attribution

Historical and current-season match records sourced from [football-data.co.uk](https://www.football-data.co.uk/). Bivariate scoreline modeling grounded in Dixon & Coles (1997), *Modelling Association Football Scores and Inefficiencies in the Football Betting Market*.
