import httpx
from typing import Dict, Any, List

class FotMobClient:
    """Unofficial client targeting FotMob's internal JSON endpoints for live stats."""

    def __init__(self):
        self.base_url = "https://www.fotmob.com/api"
        self.headers = {
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        }

    def get_match_details(self, match_id: str) -> Dict[str, Any]:
        """Fetches detailed state of an active/finished match (lineups, momentum, stats)."""
        url = f"{self.base_url}/matchDetails"
        params = {"matchId": match_id}
        with httpx.Client() as client:
            response = client.get(url, params=params, headers=self.headers, timeout=10.0)
            response.raise_for_status()
            return response.json()

    def get_live_events(self, match_id: str) -> List[Dict[str, Any]]:
        """Parses the text commentary feed to extract events (goals, cards, substitutions)."""
        details = self.get_match_details(match_id)
        # Match events are nested inside the content.comentary list
        content = details.get("content", {})
        commentary = content.get("commentary", {})
        return commentary.get("commentaryItems", [])

    def get_live_stats(self, match_id: str) -> Dict[str, Any]:
        """Extracts shots, xG, possession, and attack intensity."""
        details = self.get_match_details(match_id)
        content = details.get("content", {})
        stats = content.get("stats", {})
        return stats.get("stats", [])
