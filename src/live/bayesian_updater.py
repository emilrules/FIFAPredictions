from typing import Tuple, Dict, Any

class BayesianUpdater:
    """Updates match outcome probabilities in real-time using Bayesian inference."""

    def __init__(self, pre_match_prior: Tuple[float, float, float]):
        """
        pre_match_prior: (P(HomeWin), P(Draw), P(AwayWin)) from pre-match ensemble.
        """
        self.prior = list(pre_match_prior)
        # Normalize prior
        total = sum(self.prior)
        self.current_probabilities = [p / total for p in self.prior]

    def apply_event_likelihood(self, event_type: str, team: str, minute: int) -> Tuple[float, float, float]:
        """
        Updates internal probability states based on match events.
        team: 'home' or 'away' indicating which team triggered the event.
        Returns the updated (home_win, draw, away_win) probabilities.
        """
        # Time remaining multiplier
        # Events happening late have a larger impact on shifting win probability
        time_elapsed_ratio = min(1.0, minute / 90.0)
        time_factor = 1.0 + (time_elapsed_ratio * 1.5)

        # Baseline Likelihood Multipliers (prior odds updates)
        # 0: home_win, 1: draw, 2: away_win
        multipliers = [1.0, 1.0, 1.0]

        if event_type == "goal":
            if team == "home":
                multipliers[0] = 2.5 * time_factor   # Increase home win odds
                multipliers[1] = 0.6 / time_factor   # Decrease draw odds
                multipliers[2] = 0.3 / time_factor   # Decrease away win odds
            else:
                multipliers[0] = 0.3 / time_factor
                multipliers[1] = 0.6 / time_factor
                multipliers[2] = 2.5 * time_factor

        elif event_type == "red_card":
            # Red cards penalize the team severely
            if team == "home":
                multipliers[0] = 0.45 * (1.0 / time_factor)
                multipliers[1] = 1.1                  # Draws become slightly more likely
                multipliers[2] = 1.8 * time_factor
            else:
                multipliers[0] = 1.8 * time_factor
                multipliers[1] = 1.1
                multipliers[2] = 0.45 * (1.0 / time_factor)

        elif event_type == "substitution_key_out":
            # Star player substituted out negatively affects winning probability
            if team == "home":
                multipliers[0] = 0.90
                multipliers[2] = 1.05
            else:
                multipliers[0] = 1.05
                multipliers[2] = 0.90

        # Apply multipliers using Bayes update rule: Posterior ∝ Prior × Likelihood
        updated = [self.current_probabilities[i] * multipliers[i] for i in range(3)]
        
        # Renormalize to ensure sum == 1.0
        total_sum = sum(updated)
        if total_sum > 0:
            self.current_probabilities = [val / total_sum for val in updated]

        return tuple(self.current_probabilities)

    def apply_momentum_adjustment(self, momentum_score: float) -> Tuple[float, float, float]:
        """
        Applies a slight continuous adjustment to reflect sustained attacking pressure.
        momentum_score: float between -1.0 (away pressure) and 1.0 (home pressure)
        """
        # Minor adjustment (caps shifting impact at ±2%)
        adjustment = momentum_score * 0.02
        
        # Apply adjustment to win categories, taking it from the other team
        p_home, p_draw, p_away = self.current_probabilities
        
        if adjustment > 0:  # Home pressure
            shift = min(p_away, adjustment)
            p_home += shift
            p_away -= shift
        else:               # Away pressure
            shift = min(p_home, abs(adjustment))
            p_home -= shift
            p_away += shift
            
        self.current_probabilities = [p_home, p_draw, p_away]
        return tuple(self.current_probabilities)
