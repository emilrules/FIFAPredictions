import httpx
from typing import Dict, Any, List
from src.config import FOOTBALL_DATA_ORG_API_KEY, FOOTBALL_DATA_ORG_BASE_URL

class FootballDataClient:
    """Client for the football-data.org REST API (v4)."""

    def __init__(self):
        self.headers = {}
        if FOOTBALL_DATA_ORG_API_KEY:
            self.headers["X-Auth-Token"] = FOOTBALL_DATA_ORG_API_KEY

    def get_competitions(self) -> List[Dict[str, Any]]:
        """Fetches list of supported competitions."""
        url = f"{FOOTBALL_DATA_ORG_BASE_URL}/competitions"
        with httpx.Client() as client:
            response = client.get(url, headers=self.headers)
            response.raise_for_status()
            return response.json().get("competitions", [])

    def get_matches(self, competition_id: str = "WC") -> List[Dict[str, Any]]:
        """Fetches fixtures and matches list for a competition (default WC: World Cup)."""
        url = f"{FOOTBALL_DATA_ORG_BASE_URL}/competitions/{competition_id}/matches"
        with httpx.Client() as client:
            response = client.get(url, headers=self.headers)
            response.raise_for_status()
            return response.json().get("matches", [])

    def get_standings(self, competition_id: str = "WC") -> List[Dict[str, Any]]:
        """Fetches group stage tables and standings."""
        url = f"{FOOTBALL_DATA_ORG_BASE_URL}/competitions/{competition_id}/standings"
        with httpx.Client() as client:
            response = client.get(url, headers=self.headers)
            response.raise_for_status()
            return response.json().get("standings", [])
