import numpy as np
from typing import List, Dict, Any, Tuple

def calculate_rps(predictions: Tuple[float, float, float], outcome: str) -> float:
    """
    Calculates the Ranked Probability Score (RPS) for a three-category outcome (win, draw, loss).
    predictions: Tuple/list containing (P(HomeWin), P(Draw), P(AwayWin))
    outcome: 'home_win', 'draw', or 'away_win'
    """
    p = np.array(predictions)
    
    # Map outcome to one-hot vector
    if outcome == 'home_win':
        o = np.array([1.0, 0.0, 0.0])
    elif outcome == 'draw':
        o = np.array([0.0, 1.0, 0.0])
    else:  # away_win
        o = np.array([0.0, 0.0, 1.0])
        
    cum_p = np.cumsum(p)
    cum_o = np.cumsum(o)
    
    # RPS formula: 1 / (N - 1) * sum((cum_p_i - cum_o_i)^2) for i = 1 to N-1
    # Here N = 3 classes (0=home_win, 1=draw, 2=away_win)
    rps = 0.5 * np.sum((cum_p[:-1] - cum_o[:-1]) ** 2)
    return float(rps)

def run_walk_forward_backtest(matches: List[Dict[str, Any]], 
                              start_index: int, 
                              step_size: int, 
                              elo_model: Any, 
                              dc_model: Any) -> Dict[str, Any]:
    """
    Performs walk-forward backtesting.
    We train the models up to a certain match index, predict the next `step_size` matches,
    evaluate accuracy and RPS, then advance.
    """
    rps_scores_elo = []
    rps_scores_dc = []
    correct_elo = 0
    correct_dc = 0
    total_predictions = 0

    num_matches = len(matches)
    for i in range(start_index, num_matches, step_size):
        train_matches = matches[:i]
        test_matches = matches[i:min(i + step_size, num_matches)]

        if not test_matches:
            break

        # 1. Fit Dixon-Coles model on training data
        # We can implement a time-decay weight factor
        weights = np.exp(-1 * (i - np.arange(len(train_matches))) * 0.0001)
        dc_model.fit(train_matches, weights=weights)

        # 2. Reset and build Elo ratings sequentially on training data
        elo_model.ratings = {}
        for m in train_matches:
            elo_model.update_ratings(
                m['home_team'], m['away_team'], 
                m['home_goals'], m['away_goals'],
                match_type=m.get('match_type', 'friendly'),
                is_neutral=m.get('is_neutral', False)
            )

        # 3. Predict the test block matches
        for m in test_matches:
            # Determine actual outcome
            if m['home_goals'] > m['away_goals']:
                actual = 'home_win'
            elif m['home_goals'] < m['away_goals']:
                actual = 'away_win'
            else:
                actual = 'draw'

            # Pre-match predictions
            prob_elo = elo_model.get_match_probabilities(
                m['home_team'], m['away_team'], is_neutral=m.get('is_neutral', False)
            )
            prob_dc = dc_model.predict_match_outcome(
                m['home_team'], m['away_team'], is_neutral=m.get('is_neutral', False)
            )

            # Evaluate Elo
            pred_outcome_elo = ['home_win', 'draw', 'away_win'][np.argmax(prob_elo)]
            if pred_outcome_elo == actual:
                correct_elo += 1
            rps_elo = calculate_rps(prob_elo, actual)
            rps_scores_elo.append(rps_elo)

            # Evaluate Dixon-Coles
            pred_outcome_dc = ['home_win', 'draw', 'away_win'][np.argmax(prob_dc)]
            if pred_outcome_dc == actual:
                correct_dc += 1
            rps_dc = calculate_rps(prob_dc, actual)
            rps_scores_dc.append(rps_dc)

            total_predictions += 1

    accuracy_elo = correct_elo / total_predictions if total_predictions > 0 else 0
    accuracy_dc = correct_dc / total_predictions if total_predictions > 0 else 0

    return {
        "total_predictions": total_predictions,
        "elo": {
            "accuracy": accuracy_elo,
            "mean_rps": float(np.mean(rps_scores_elo)) if rps_scores_elo else 0.0
        },
        "dixon_coles": {
            "accuracy": accuracy_dc,
            "mean_rps": float(np.mean(rps_scores_dc)) if rps_scores_dc else 0.0
        }
    }
