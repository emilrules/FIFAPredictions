import unicodedata
from typing import Dict, List, Optional
from difflib import SequenceMatcher

# Manual override dictionary for common variation in international team names
TEAM_ALIASES = {
    "united states": "usa",
    "us": "usa",
    "south korea": "korea republic",
    "south korea": "korea republic",
    "saudi arabia": "saudi arabia",
    "côte d'ivoire": "ivory coast",
    "cote d'ivoire": "ivory coast",
    "ir iran": "iran",
    "republic of ireland": "ireland",
}

def normalize_string(s: str) -> str:
    """Removes accents, lowercase string, and folds characters to ASCII."""
    # Convert to normal form decomposed
    s = unicodedata.normalize("NFD", s)
    # Filter out combining marks
    s = "".join([c for c in s if not unicodedata.combining(c)])
    return s.strip().lower()

class DataReconciler:
    """Fuzzy mapping service to align entities between free APIs and scrapers."""

    def __init__(self):
        self.team_registry: List[str] = []

    def register_teams(self, teams: List[str]) -> None:
        """Loads valid canonical team names into search space."""
        self.team_registry = [normalize_string(t) for t in teams]

    def reconcile_team(self, team_name: str) -> Optional[str]:
        """Maps incoming team name to canonical name. Returns canonical name or None."""
        norm_name = normalize_string(team_name)
        
        # Check alias dictionary
        if norm_name in TEAM_ALIASES:
            norm_name = TEAM_ALIASES[norm_name]

        # Exact match
        if norm_name in self.team_registry:
            idx = self.team_registry.index(norm_name)
            return self.team_registry[idx]

        # Fuzzy match (Levenshtein/Gestalt similarity ratio > 0.85)
        best_match = None
        best_ratio = 0.0
        
        for canonical in self.team_registry:
            ratio = SequenceMatcher(None, norm_name, canonical).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_match = canonical

        if best_ratio >= 0.85:
            return best_match

        return None

    def reconcile_player(self, player_name: str, candidates: List[str]) -> Optional[str]:
        """Resolves fuzzy player name against a list of candidates from a specific match squad."""
        norm_name = normalize_string(player_name)
        
        best_match = None
        best_ratio = 0.0
        
        for cand in candidates:
            norm_cand = normalize_string(cand)
            # Check direct subset match (e.g. "Messi" in "Lionel Messi")
            if norm_name in norm_cand or norm_cand in norm_name:
                return cand

            ratio = SequenceMatcher(None, norm_name, norm_cand).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_match = cand

        if best_ratio >= 0.80:
            return best_match

        return None
