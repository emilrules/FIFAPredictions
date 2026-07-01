import asyncio
import json
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
from typing import Dict, Any

# Root setup
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DASHBOARD_DIR = BASE_DIR / "dashboard"

app = FastAPI(title="FIFA World Cup 2026 Prediction API")

# Enable CORS for local testing
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mocked state for initial integration
MOCK_PREDICTION_LEDGER = [
    {
        "match_id": "WC2026-GS-A1",
        "home_team": "Brazil", "away_team": "Serbia",
        "pre_match": [0.62, 0.22, 0.16],
        "actual": "home_win", "score": "2-1"
    },
    {
        "match_id": "WC2026-GS-A2",
        "home_team": "France", "away_team": "Australia",
        "pre_match": [0.72, 0.18, 0.10],
        "actual": "home_win", "score": "3-0"
    }
]

@app.get("/api/predictions")
def get_predictions():
    """Returns pre-match predictions ledger records."""
    return {"status": "success", "data": MOCK_PREDICTION_LEDGER}

@app.get("/api/tournament/standings")
def get_standings():
    """Returns simulated group standings and progress probabilities."""
    return {
        "status": "success",
        "standings": {
            "Group A": [
                {"team": "Brazil", "points": 9, "prob_r16": 0.96},
                {"team": "Serbia", "points": 4, "prob_r16": 0.52},
                {"team": "Switzerland", "points": 4, "prob_r16": 0.48},
                {"team": "Cameroon", "points": 0, "prob_r16": 0.04}
            ]
        }
    }

@app.get("/api/live/{match_id}/stream")
async def live_stream(match_id: str):
    """
    Server-Sent Events (SSE) stream simulating live match updates.
    Sends home_win/draw/away_win probability updates and game events.
    """
    async def event_generator():
        # Match timeline simulation: starting at 0-0, home team scores, away team equalizes
        timeline = [
            {"minute": 0, "home": 0.62, "draw": 0.22, "away": 0.16, "event": "Kickoff", "momentum": "neutral"},
            {"minute": 15, "home": 0.64, "draw": 0.21, "away": 0.15, "event": "Home Pressure", "momentum": "home"},
            {"minute": 34, "home": 0.95, "draw": 0.03, "away": 0.02, "event": "⚽ Goal! Brazil [1] - 0 Serbia (Vinicius Jr 34')", "momentum": "home"},
            {"minute": 67, "home": 0.72, "draw": 0.13, "away": 0.15, "event": "🟥 Red Card! Brazil player sent off", "momentum": "away"},
            {"minute": 85, "home": 0.08, "draw": 0.03, "away": 0.89, "event": "⚽ Goal! Brazil 1 - [1] Serbia (Equalizer 85')", "momentum": "away"}
        ]
        
        for idx, state in enumerate(timeline):
            payload = {
                "minute": state["minute"],
                "home_win": state["home"],
                "draw": state["draw"],
                "away_win": state["away"],
                "last_event": state["event"],
                "momentum": state["momentum"]
            }
            yield f"event: probability_update\ndata: {json.dumps(payload)}\n\n"
            # Pause 4 seconds between events to simulate live updates
            await asyncio.sleep(4.0)
            
    return StreamingResponse(event_generator(), media_type="text/event-stream")

# Serve dashboard static assets
app.mount("/", StaticFiles(directory=str(DASHBOARD_DIR), html=True), name="dashboard")
