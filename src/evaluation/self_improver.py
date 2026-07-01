import numpy as np
from typing import Dict, List, Any, Tuple

class SelfImprover:
    """Monitors model metrics, detects performance drift, and recalibrates model weights."""

    def __init__(self, rps_warning_threshold: float = 0.18, rps_critical_threshold: float = 0.22):
        self.rps_warning_threshold = rps_warning_threshold
        self.rps_critical_threshold = rps_critical_threshold

    def calculate_drift(self, reference_rps: List[float], current_rps: List[float]) -> Dict[str, Any]:
        """
        Evaluates prediction drift using the Kolmogorov-Smirnov test on RPS scores
        (as recommended by senior-ml-engineer patterns).
        """
        from scipy.stats import ks_2samp
        
        if len(reference_rps) < 5 or len(current_rps) < 5:
            return {"drift_detected": False, "p_value": 1.0}

        statistic, p_value = ks_2samp(reference_rps, current_rps)
        # p_value < 0.05 indicates the distributions differ significantly (drift detected)
        return {
            "drift_detected": p_value < 0.05,
            "ks_statistic": float(statistic),
            "p_value": float(p_value)
        }

    def evaluate_recent_performance(self, ledger_records: List[Dict[str, Any]], window_size: int = 10) -> Dict[str, Any]:
        """
        Analyzes the last N matches to determine if retraining or weight adjustments are required.
        """
        if len(ledger_records) < window_size:
            return {"action": "none", "reason": "Insufficient matches logged."}

        recent = ledger_records[-window_size:]
        avg_rps = np.mean([r["scoring"]["rps"] for r in recent])
        accuracy = np.mean([1.0 if r["scoring"]["correct_outcome"] else 0.0 for r in recent])

        if avg_rps >= self.rps_critical_threshold:
            return {
                "action": "full_retrain",
                "reason": f"Critical degradation: avg RPS={avg_rps:.4f} >= {self.rps_critical_threshold}",
                "avg_rps": avg_rps,
                "accuracy": accuracy
            }
        elif avg_rps >= self.rps_warning_threshold:
            return {
                "action": "recalibrate_weights",
                "reason": f"Warning threshold reached: avg RPS={avg_rps:.4f} >= {self.rps_warning_threshold}",
                "avg_rps": avg_rps,
                "accuracy": accuracy
            }
        
        return {
            "action": "none",
            "reason": f"Performance stable: avg RPS={avg_rps:.4f}",
            "avg_rps": avg_rps,
            "accuracy": accuracy
        }

    def recalibrate_ensemble_weights(self, current_weights: List[float], 
                                    sub_model_rps: Dict[str, List[float]], 
                                    learning_rate: float = 0.1) -> List[float]:
        """
        Applies exponential update rules to shift weights towards models with lower RPS.
        """
        avg_rps = {model: np.mean(scores) for model, scores in sub_model_rps.items()}
        models = list(avg_rps.keys())
        
        # Exponential update: w_new = w_old * exp(-learning_rate * avg_rps)
        updated_weights = []
        for i, model in enumerate(models):
            weight = current_weights[i]
            loss = avg_rps[model]
            updated_weights.append(weight * np.exp(-learning_rate * loss))
            
        # Normalize weights so they sum to 1.0
        total = sum(updated_weights)
        return [w / total for w in updated_weights]
