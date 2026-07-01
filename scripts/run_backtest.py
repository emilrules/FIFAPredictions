import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
from src.models.elo import EloModel
from src.models.dixon_coles import DixonColesModel
from src.evaluation.backtest import run_walk_forward_backtest

def generate_synthetic_match_data(num_matches: int = 200) -> list:
    """Generates synthetic match records between a set of countries to verify models."""
    np.random.seed(42)
    teams = ["Brazil", "Argentina", "France", "England", "Germany", "Spain", "Italy", "Belgium"]
    # Give teams some true attack/defense strengths to make it learnable
    strengths = {
        "Brazil": (1.8, -0.9),
        "Argentina": (1.6, -0.8),
        "France": (1.7, -0.85),
        "England": (1.4, -0.7),
        "Germany": (1.3, -0.65),
        "Spain": (1.2, -0.75),
        "Italy": (1.0, -0.8),
        "Belgium": (1.1, -0.6)
    }

    matches = []
    for _ in range(num_matches):
        t1, t2 = np.random.choice(teams, size=2, replace=False)
        is_neutral = np.random.choice([True, False], p=[0.7, 0.3])
        
        # Calculate goal rate based on true strengths
        att1, def1 = strengths[t1]
        att2, def2 = strengths[t2]
        
        home_adv = 0.25 if not is_neutral else 0.0
        lambda_val = np.exp(att1 + def2 + home_adv)
        mu_val = np.exp(att2 + def1)
        
        goals1 = np.random.poisson(lambda_val)
        goals2 = np.random.poisson(mu_val)
        
        matches.append({
            "home_team": t1,
            "away_team": t2,
            "home_goals": int(goals1),
            "away_goals": int(goals2),
            "is_neutral": bool(is_neutral),
            "match_type": "wc_group" if np.random.rand() > 0.5 else "friendly"
        })
    return matches

def main():
    print("Generating synthetic football history for backtest verification...")
    matches = generate_synthetic_match_data(300)
    print(f"Generated {len(matches)} matches.")

    elo = EloModel()
    dc = DixonColesModel()

    print("Running walk-forward backtest (starting at match 150, step size 10)...")
    results = run_walk_forward_backtest(matches, start_index=150, step_size=10, elo_model=elo, dc_model=dc)

    print("\nBacktest Complete!")
    print("---------------------------------")
    print(f"Total Matches Predicted: {results['total_predictions']}")
    print(f"Elo Model Accuracy:      {results['elo']['accuracy'] * 100:.2f}%")
    print(f"Elo Model Mean RPS:      {results['elo']['mean_rps']:.4f}")
    print(f"Dixon-Coles Accuracy:    {results['dixon_coles']['accuracy'] * 100:.2f}%")
    print(f"Dixon-Coles Mean RPS:    {results['dixon_coles']['mean_rps']:.4f}")
    print("---------------------------------")

if __name__ == "__main__":
    main()
