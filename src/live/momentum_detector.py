from collections import deque
from typing import Dict, Any, List

class MomentumState:
    def __init__(self, score: float, shift_detected: bool, dominant_team: str, minute: int):
        self.score = score
        self.shift_detected = shift_detected
        self.dominant_team = dominant_team
        self.minute = minute

class MomentumTracker:
    """Tracks game momentum using rolling event frequencies and xG accumulation."""

    def __init__(self, window_minutes: int = 5):
        self.window = window_minutes
        self.events_buffer: List[Dict[str, Any]] = []

    def update(self, new_events: List[Dict[str, Any]], current_minute: int) -> MomentumState:
        """
        Processes new events and computes a momentum score (-1.0 to 1.0).
        Positive indicates home team momentum, negative indicates away team.
        """
        self.events_buffer.extend(new_events)
        
        # Filter to keep only events within the sliding time window
        cutoff = current_minute - self.window
        self.events_buffer = [e for e in self.events_buffer if e.get("minute", 0) >= cutoff]

        home_xg_rate = 0.0
        away_xg_rate = 0.0
        home_attacks = 0
        away_attacks = 0

        for e in self.events_buffer:
            is_home = e.get("team") == "home"
            e_type = e.get("type", "")
            
            # Sum up xG metrics
            xg = e.get("xg", 0.0)
            if is_home:
                home_xg_rate += xg
            else:
                away_xg_rate += xg

            # Count pressure indicators
            if e_type in ["shot", "corner", "dangerous_attack"]:
                if is_home:
                    home_attacks += 1
                else:
                    away_attacks += 1

        # Calculate momentum score
        # 60% weight on accumulated xG rate, 40% on attack density
        xg_delta = home_xg_rate - away_xg_rate
        attack_delta = (home_attacks - away_attacks) / max(1, self.window)
        
        momentum_score = 0.6 * xg_delta + 0.4 * attack_delta
        # Constrain between -1.0 and 1.0
        momentum_score = max(-1.0, min(1.0, momentum_score))

        shift_detected = abs(momentum_score) > 0.15
        if momentum_score > 0.15:
            dominant_team = "home"
        elif momentum_score < -0.15:
            dominant_team = "away"
        else:
            dominant_team = "neutral"

        return MomentumState(
            score=momentum_score,
            shift_detected=shift_detected,
            dominant_team=dominant_team,
            minute=current_minute
        )
