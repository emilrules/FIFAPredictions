import xgboost as xgb
import numpy as np
from pathlib import Path
from typing import Tuple

class XGBoostMatchPredictor:
    """Wrapper around XGBoost for football match outcome probability predictions."""

    def __init__(self):
        self.model = xgb.XGBClassifier(
            objective="multi:softprob",
            num_class=3,  # 0: home_win, 1: draw, 2: away_win
            max_depth=4,
            learning_rate=0.05,
            n_estimators=150,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42
        )
        self.is_trained = False

    def train(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Trains the XGBoost classifier.
        X: Feature matrix of shape (n_samples, 38)
        y: Integer array of shape (n_samples,) representing outcomes (0: home_win, 1: draw, 2: away_win)
        """
        self.model.fit(X, y)
        self.is_trained = True

    def predict_probabilities(self, X: np.ndarray) -> Tuple[float, float, float]:
        """
        Predicts match probabilities for a single match feature vector.
        Returns (home_win, draw, away_win) probabilities.
        """
        if not self.is_trained:
            # Neutral fallback prior if model isn't trained yet
            return 0.38, 0.24, 0.38

        # Ensure X is 2D
        if len(X.shape) == 1:
            X = np.expand_dims(X, axis=0)

        preds = self.model.predict_proba(X)[0]
        return float(preds[0]), float(preds[1]), float(preds[2])

    def save_model(self, filepath: Path) -> None:
        """Saves model to filepath."""
        filepath.parent.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(filepath))

    def load_model(self, filepath: Path) -> None:
        """Loads model from filepath."""
        self.model = xgb.XGBClassifier()
        self.model.load_model(str(filepath))
        self.is_trained = True
