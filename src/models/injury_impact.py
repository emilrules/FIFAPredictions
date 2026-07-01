from typing import List, Dict, Any

# Positional weights representing tactical importance
POSITION_WEIGHTS = {
    "GK": 0.08,   # Goalkeeper
    "CB": 0.10,   # Central Defender
    "FB": 0.09,   # Fullback
    "DM": 0.11,   # Defensive Midfielder
    "CM": 0.12,   # Central Midfielder
    "AM": 0.13,   # Attacking Midfielder
    "WG": 0.12,   # Winger
    "ST": 0.15,   # Striker
}

class InjuryImpactCalculator:
    """Calculates team rating penalties based on injured / unavailable players."""

    def __init__(self, default_squad_value: float = 100_000_000.0):
        self.default_squad_value = default_squad_value

    def calculate_penalty(self, squad_value: float, missing_players: List[Dict[str, Any]]) -> float:
        """
        Calculates the Elo penalty (0.0 to 30.0 points) for a team.
        missing_players: list of dicts with keys 'position' (GK, CB, etc.),
                         'market_value' (float), and 'qualifying_minutes' (float).
        """
        if not missing_players:
            return 0.0

        if squad_value <= 0:
            squad_value = self.default_squad_value

        total_impact = 0.0
        for player in missing_players:
            pos = player.get("position", "CM")
            pos_weight = POSITION_WEIGHTS.get(pos, 0.10)
            
            # 1. Market value ratio (how expensive is this player relative to the squad)
            val_ratio = player.get("market_value", 0.0) / squad_value
            
            # 2. Minutes played ratio (representing player dependency)
            # Assumes max possible minutes in qualifying is 1000
            min_ratio = min(1.0, player.get("qualifying_minutes", 0.0) / 1000.0)
            
            # 3. Quality gap (Star player vs backup estimation)
            # If the player represents a huge portion of market value, backup gap is higher
            quality_gap = 1.0 if val_ratio > 0.05 else 0.5

            # Combine weights
            player_impact = pos_weight * (0.4 * val_ratio + 0.3 * min_ratio + 0.3 * quality_gap)
            total_impact += player_impact

        # Convert impact factor to Elo rating deduction (cap at 30 Elo points)
        elo_penalty = min(30.0, total_impact * 120.0)
        return elo_penalty
