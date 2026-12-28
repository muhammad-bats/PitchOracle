"""
FastAPI Backend for Football Match Forecaster & Score Predictor.
Provides REST API endpoints for predictions, fixtures, standings, H2H, model telemetry,
and serves the interactive frontend application.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.data_loader import (
    LEAGUES,
    sync_live_football_data_uk,
)
from backend.ml.predictor import MatchPredictorEngine

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

# Initialize engine immediately from bundled CSV + cached models (zero network blocking on boot)
predictor_engine = MatchPredictorEngine(auto_sync_on_boot=False)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    # Trigger live current-season sync in a non-blocking background thread after startup
    predictor_engine.start_background_boot_sync()
    yield


app = FastAPI(
    title="PitchOracle — Football Match Forecaster & Score Predictor API",
    description="Hybrid ML Ensemble (XGBoost + Random Forest + Dixon-Coles Monte Carlo) across Premier League, La Liga, Bundesliga, Serie A, Ligue 1 & Champions League.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    home_team: str = Field(..., description="Canonical name of the home team")
    away_team: str = Field(..., description="Canonical name of the away team")
    league: Optional[str] = Field("PL", description="Competition code (PL, PD, BL1, SA, FL1, CL)")
    home_form_boost: float = Field(0.0, ge=-1.0, le=1.0, description="What-If modifier for home form (-1.0 to +1.0)")
    away_form_boost: float = Field(0.0, ge=-1.0, le=1.0, description="What-If modifier for away form (-1.0 to +1.0)")
    tactical_tempo: float = Field(0.0, ge=-1.0, le=1.0, description="What-If modifier for match tempo (-1.0 to +1.0)")
    neutral_venue: bool = Field(False, description="Simulate on neutral ground (e.g. UCL Final)")


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "engine": "XGBoost + Random Forest + Dixon-Coles Monte Carlo",
        "leagues": list(LEAGUES.keys()),
        "total_matches_indexed": predictor_engine.metrics.get("total_historical_matches", 0),
        "sync_in_progress": predictor_engine.sync_in_progress,
        "last_sync": predictor_engine.last_sync_summary,
    }


@app.get("/api/leagues")
def list_leagues() -> Dict[str, Any]:
    return {"leagues": predictor_engine.get_cached_leagues()}


@app.get("/api/teams")
def list_teams(league: Optional[str] = Query(None, description="Filter by competition code")) -> Dict[str, Any]:
    if league and league != "ALL" and league not in LEAGUES:
        raise HTTPException(status_code=404, detail=f"Unknown league code: {league}")
    return {"teams": predictor_engine.get_cached_teams(league)}


@app.get("/api/fixtures")
def list_fixtures(league: Optional[str] = Query("ALL", description="Competition filter")) -> Dict[str, Any]:
    return {"fixtures": predictor_engine.get_cached_fixtures(league)}


@app.get("/api/standings/{league_code}")
def get_standings(league_code: str) -> Dict[str, Any]:
    if league_code not in LEAGUES:
        raise HTTPException(status_code=404, detail=f"Unknown league: {league_code}")
    return {
        "league": LEAGUES[league_code],
        "standings": predictor_engine.get_cached_standings(league_code),
    }


@app.post("/api/predict")
def predict_match_post(req: PredictRequest) -> Dict[str, Any]:
    if req.home_team == req.away_team:
        raise HTTPException(status_code=400, detail="Home and Away teams must be different clubs.")
    try:
        return predictor_engine.predict_fixture(
            home_team=req.home_team,
            away_team=req.away_team,
            league_code=req.league,
            home_form_boost=req.home_form_boost,
            away_form_boost=req.away_form_boost,
            tactical_tempo=req.tactical_tempo,
            neutral_venue=req.neutral_venue,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/predict")
def predict_match_get(
    home_team: str = Query(...),
    away_team: str = Query(...),
    league: str = Query("PL"),
    home_form_boost: float = Query(0.0),
    away_form_boost: float = Query(0.0),
    tactical_tempo: float = Query(0.0),
    neutral_venue: bool = Query(False),
) -> Dict[str, Any]:
    if home_team == away_team:
        raise HTTPException(status_code=400, detail="Home and Away teams must be different clubs.")
    try:
        return predictor_engine.predict_fixture(
            home_team=home_team,
            away_team=away_team,
            league_code=league,
            home_form_boost=home_form_boost,
            away_form_boost=away_form_boost,
            tactical_tempo=tactical_tempo,
            neutral_venue=neutral_venue,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/model-metrics")
def get_model_metrics() -> Dict[str, Any]:
    return predictor_engine.metrics


@app.post("/api/sync-data")
def sync_data_and_retrain(
    league: Optional[str] = Query("PL", description="Active competition code for updated standings")
) -> Dict[str, Any]:
    sync_res = sync_live_football_data_uk()
    predictor_engine.last_sync_summary = sync_res
    if sync_res.get("data_changed"):
        metrics = predictor_engine.reload_data_and_retrain(force_regenerate=False)
    else:
        metrics = predictor_engine.metrics
    target_lg = league if (league and league != "ALL" and league in LEAGUES) else "PL"
    standings = predictor_engine.get_cached_standings(target_lg)
    return {
        "sync": sync_res,
        "metrics": metrics,
        "league": LEAGUES[target_lg],
        "standings": standings,
    }


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_frontend() -> FileResponse:
    return FileResponse(str(FRONTEND_DIR / "index.html"))
