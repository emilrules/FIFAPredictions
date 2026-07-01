import math
from typing import Dict, Tuple

class EloModel:
    def __init__(self, default_elo: float = 1500.0):
        self.default_elo = default_elo
        self.ratings: Dict[str, float] = {}

    def get_rating(self, team: str) -> float:
        return self.ratings.get(team, self.default_elo)

    def set_rating(self, team: str, rating: float) -> None:
        self.ratings[team] = rating

    def calculate_expected(self, rating_a: float, rating_b: float) -> float:
        """Calculates expected score of team A against team B."""
        return 1.0 / (1.0 + math.pow(10.0, (rating_b - rating_a) / 400.0))

    def get_match_probabilities(self, home_team: str, away_team: str, 
                                 is_neutral: bool = False, 
                                 home_has_host_boost: bool = False,
                                 away_has_host_boost: bool = False) -> Tuple[float, float, float]:
        """
        Calculates probabilities (home_win, draw, away_win) using team Elos.
        Includes options for neutral venue adjustment and host nation boost.
        """
        home_elo = self.get_rating(home_team)
        away_elo = self.get_rating(away_team)

        # Apply adjustments
        if not is_neutral:
            # Typical home advantage adjustment
            home_elo += 100.0
        else:
            # Neutral ground slight correction
            home_elo += 30.0

        if home_has_host_boost:
            home_elo += 40.0
        if away_has_host_boost:
            away_elo += 40.0

        expected_home = self.calculate_expected(home_elo, away_elo)
        expected_away = self.calculate_expected(away_elo, home_elo)

        # Elo rating systems map win/draw/loss on a continuous scale.
        # To map this to 3 discrete outcomes (Win, Draw, Loss), we use a calibrated draw threshold.
        # Draw probability peaks when Elos are equal.
        elo_diff = abs(home_elo - away_elo)
        # Empirical draw probability curve based on historical international match outcomes
        draw_prob = 0.26 * math.exp(- (elo_diff / 500.0) ** 2)

        # Scale home and away probabilities around the draw margin
        remaining = 1.0 - draw_prob
        total_expected = expected_home + expected_away
        
        home_win_prob = (expected_home / total_expected) * remaining
        away_win_prob = (expected_away / total_expected) * remaining

        return home_win_prob, draw_prob, away_win_prob

    def update_ratings(self, home_team: str, away_team: str, 
                       home_goals: int, away_goals: int, 
                       match_type: str = "friendly",
                       is_neutral: bool = False,
                       home_has_host_boost: bool = False,
                       away_has_host_boost: bool = False) -> Tuple[float, float]:
        """
        Updates Elo ratings based on match results.
        Returns the delta changes for home and away teams.
        """
        home_elo = self.get_rating(home_team)
        away_elo = self.get_rating(away_team)

        # Calculate expected scores (not outcome probabilities)
        adj_home_elo = home_elo + (30.0 if is_neutral else 100.0) + (40.0 if home_has_host_boost else 0.0)
        adj_away_elo = away_elo + (40.0 if away_has_host_boost else 0.0)

        exp_home = self.calculate_expected(adj_home_elo, adj_away_elo)
        exp_away = 1.0 - exp_home

        # Map actual outcome: Win=1, Draw=0.5, Loss=0
        if home_goals > away_goals:
            actual_home = 1.0
            actual_away = 0.0
        elif home_goals < away_goals:
            actual_home = 0.0
            actual_away = 1.0
        else:
            actual_home = 0.5
            actual_away = 0.5

        # Determine K-factor based on match type
        if match_type == "wc_knockout":
            k = 60
        elif match_type == "wc_group":
            k = 50
        elif match_type == "qualifier":
            k = 40
        else:
            k = 20

        # Goal margin multiplier (penalizes or rewards blowouts)
        goal_diff = abs(home_goals - away_goals)
        if goal_diff <= 1:
            multiplier = 1.0
        elif goal_diff == 2:
            multiplier = 1.5
        else:
            multiplier = (11.0 + goal_diff) / 8.0

        home_delta = k * multiplier * (actual_home - exp_home)
        away_delta = k * multiplier * (actual_away - exp_away)

        self.set_rating(home_team, home_elo + home_delta)
        self.set_rating(away_team, away_elo + away_delta)

        return home_delta, away_delta
