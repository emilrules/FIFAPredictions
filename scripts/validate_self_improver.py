import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.evaluation.self_improver import SelfImprover

def main():
    print("---------------------------------------------------------------")
    print("Validating Self-Improving Feedback Loop & MLOps Drift Detection")
    print("---------------------------------------------------------------")

    improver = SelfImprover(rps_warning_threshold=0.18, rps_critical_threshold=0.22)

    # 1. Simulate prediction ledger records
    # Let's mock a ledger where predictions degrade over time (increasing RPS)
    ledger_records = []
    for i in range(10):
        # Gradual performance degradation
        rps = 0.12 + (i * 0.012)
        ledger_records.append({
            "match_id": f"match_{i}",
            "scoring": {
                "rps": rps,
                "correct_outcome": i < 7
            }
        })

    # Evaluate performance
    status = improver.evaluate_recent_performance(ledger_records, window_size=10)
    print("Performance Evaluation:")
    print(f"  Status Action:  {status['action']}")
    print(f"  Status Reason:  {status['reason']}")
    print(f"  Avg Test RPS:   {status['avg_rps']:.4f}")
    print(f"  Accuracy:       {status['accuracy']*100:.1f}%")

    # 2. Recalibrate ensemble weights
    # Imagine 4 models with initial equal weights (0.25 each)
    # Model 3 (XGBoost) does best (avg RPS = 0.11)
    # Model 1 (Elo) does worst (avg RPS = 0.22)
    weights = [0.25, 0.25, 0.25, 0.25]
    sub_model_rps = {
        "elo": [0.22, 0.24, 0.20],
        "dixon_coles": [0.18, 0.19, 0.17],
        "xgboost": [0.11, 0.12, 0.10],
        "timesfm": [0.14, 0.15, 0.13]
    }
    
    new_weights = improver.recalibrate_ensemble_weights(weights, sub_model_rps)
    print("\nRecalibrating Ensemble Weights:")
    print("  Initial Weights: [Elo: 0.25, DC: 0.25, XGB: 0.25, TFM: 0.25]")
    print(f"  Recalibrated:    [Elo: {new_weights[0]:.3f}, DC: {new_weights[1]:.3f}, XGB: {new_weights[2]:.3f}, TFM: {new_weights[3]:.3f}]")

    # 3. Test KS Drift Detection
    print("\nEvaluating KS Data Drift Detection:")
    reference_rps = [0.11, 0.12, 0.10, 0.13, 0.11, 0.12, 0.09, 0.10]
    drifted_rps = [0.22, 0.24, 0.20, 0.19, 0.21, 0.23, 0.25, 0.18]
    
    drift_result = improver.calculate_drift(reference_rps, drifted_rps)
    print(f"  Drift Detected:  {drift_result['drift_detected']}")
    print(f"  KS Statistic:    {drift_result['ks_statistic']:.4f}")
    print(f"  P-Value:         {drift_result['p_value']:.4f}")
    print("---------------------------------------------------------------")

if __name__ == "__main__":
    main()
