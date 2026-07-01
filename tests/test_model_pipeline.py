import sys
import unittest
import numpy as np
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.models.elo import EloModel
from src.models.dixon_coles import DixonColesModel
from src.data.feature_store import FeatureStore
from src.models.injury_impact import InjuryImpactCalculator
from src.live.bayesian_updater import BayesianUpdater
from src.live.momentum_detector import MomentumTracker
from src.models.xgboost_model import XGBoostMatchPredictor

class TestPredictionsPipeline(unittest.TestCase):

    def setUp(self):
        # Setup clean model instances
        self.elo = EloModel()
        self.dc = DixonColesModel()
        self.store = FeatureStore()
        self.injury = InjuryImpactCalculator()

    # 1. Elo Ratings Unit Tests
    def test_elo_expected_score(self):
        # Equal ratings should yield 0.5 expectation
        self.assertAlmostEqual(self.elo.calculate_expected(1500, 1500), 0.5)
        # Higher rating should yield higher expectation
        self.assertGreater(self.elo.calculate_expected(1600, 1500), 0.5)

    def test_elo_probabilities_sum(self):
        probs = self.elo.get_match_probabilities("Brazil", "Argentina", is_neutral=True)
        self.assertAlmostEqual(sum(probs), 1.0)
        self.assertTrue(all(0.0 <= p <= 1.0 for p in probs))

    def test_elo_updates(self):
        self.elo.set_rating("Brazil", 1600)
        self.elo.set_rating("Serbia", 1400)
        
        # Friendly update
        delta_h, delta_a = self.elo.update_ratings(
            "Brazil", "Serbia", 2, 0, match_type="friendly", is_neutral=True
        )
        # Brazil won, so ratings should rise
        self.assertGreater(delta_h, 0.0)
        self.assertLess(delta_a, 0.0)
        
    # 2. Dixon-Coles Unit Tests
    def test_dixon_coles_tau(self):
        # Standard draw correction multiplier checks
        tau_0_0 = self.dc._tau(0, 0, 1.2, 0.8, -0.05)
        tau_2_2 = self.dc._tau(2, 2, 1.2, 0.8, -0.05)
        
        self.assertNotEqual(tau_0_0, 1.0)
        self.assertEqual(tau_2_2, 1.0)  # No correction above 1 goal

    def test_dixon_coles_score_matrix(self):
        self.dc.attack_parameters = {"Brazil": 1.2, "Serbia": 0.8}
        self.dc.defense_parameters = {"Brazil": -0.9, "Serbia": -0.6}
        self.dc.teams = ["Brazil", "Serbia"]
        
        matrix = self.dc.predict_score_probabilities("Brazil", "Serbia", is_neutral=True)
        self.assertAlmostEqual(np.sum(matrix), 1.0)
        self.assertEqual(matrix.shape, (9, 9))

    # 3. Feature Store Unit Tests
    def test_feature_store_shape(self):
        self.elo.set_rating("Brazil", 1600)
        self.elo.set_rating("Serbia", 1450)
        history = [
            {"home_team": "Brazil", "away_team": "Serbia", "home_goals": 2, "away_goals": 0, "is_neutral": True, "match_type": "friendly"}
        ]
        features = self.store.build_match_features(
            "Brazil", "Serbia", is_neutral=True, match_type="friendly",
            elo_model=self.elo, history=history
        )
        self.assertEqual(features.shape, (38,))
        self.assertIsInstance(features, np.ndarray)

    # 4. Injury Impact Unit Tests
    def test_injury_penalty_calculation(self):
        squad_value = 500_000_000.0  # 500M
        missing_players = [
            {"position": "ST", "market_value": 80_000_000.0, "qualifying_minutes": 850}, # Star striker
            {"position": "GK", "market_value": 20_000_000.0, "qualifying_minutes": 900}  # First GK
        ]
        penalty = self.injury.calculate_penalty(squad_value, missing_players)
        self.assertGreater(penalty, 0.0)
        self.assertLessEqual(penalty, 30.0)

    # 5. Live Bayesian Updater Unit Tests
    def test_bayesian_updater_flow(self):
        prior = (0.50, 0.30, 0.20)
        updater = BayesianUpdater(prior)
        
        # When home scores, home win probability must rise
        probs = updater.apply_event_likelihood("goal", "home", minute=20)
        self.assertGreater(probs[0], 0.50)
        self.assertAlmostEqual(sum(probs), 1.0)

        # When home gets red card, home win probability must decrease
        probs_after_red = updater.apply_event_likelihood("red_card", "home", minute=40)
        self.assertLess(probs_after_red[0], probs[0])
        self.assertAlmostEqual(sum(probs_after_red), 1.0)

    # 6. Live Momentum Detector Unit Tests
    def test_momentum_tracker_scores(self):
        tracker = MomentumTracker(window_minutes=5)
        events = [
            {"type": "dangerous_attack", "team": "home", "minute": 10, "xg": 0.0},
            {"type": "shot", "team": "home", "minute": 12, "xg": 0.35}
        ]
        state = tracker.update(events, current_minute=13)
        self.assertEqual(state.dominant_team, "home")
        self.assertGreater(state.score, 0.0)

if __name__ == "__main__":
    unittest.main()
