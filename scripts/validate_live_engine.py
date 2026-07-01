import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.live.bayesian_updater import BayesianUpdater
from src.live.momentum_detector import MomentumTracker

def print_probabilities(minute: str, probs: tuple, details: str = ""):
    print(f"  [{minute:>5}] P(HomeWin): {probs[0]*100:5.2f}% | P(Draw): {probs[1]*100:5.2f}% | P(AwayWin): {probs[2]*100:5.2f}%  <-- {details}")

def main():
    print("-----------------------------------------------------------------")
    print("Simulating Live Match Win Probability Timeline: Brazil vs Serbia")
    print("-----------------------------------------------------------------")

    # Initial pre-match prior win probabilities: Home 62%, Draw 22%, Away 16%
    prior = (0.62, 0.22, 0.16)
    updater = BayesianUpdater(prior)
    momentum = MomentumTracker(window_minutes=5)

    print_probabilities("Prior", prior, "Pre-match Baseline")

    # Minute 15: Normal play, home team shows attacking dominance
    events_15 = [
        {"type": "dangerous_attack", "team": "home", "minute": 12, "xg": 0.0},
        {"type": "shot", "team": "home", "minute": 14, "xg": 0.12}
    ]
    m_state_15 = momentum.update(events_15, current_minute=15)
    probs_15 = updater.apply_momentum_adjustment(m_state_15.score)
    print_probabilities("15'", probs_15, f"Dominance: {m_state_15.dominant_team} (score: {m_state_15.score:+.2f})")

    # Minute 34: Home team scores a goal!
    probs_34 = updater.apply_event_likelihood("goal", "home", minute=34)
    print_probabilities("34'", probs_34, "⚽ GOAL! Brazil 1 - 0 Serbia")

    # Minute 67: Home team gets a Red Card!
    probs_67 = updater.apply_event_likelihood("red_card", "home", minute=67)
    print_probabilities("67'", probs_67, "🟥 RED CARD! Brazil player sent off")

    # Minute 85: Away team scores an equalizer!
    probs_85 = updater.apply_event_likelihood("goal", "away", minute=85)
    print_probabilities("85'", probs_85, "⚽ GOAL! Brazil 1 - 1 Serbia (Equalizer)")

    print("-----------------------------------------------------------------")

if __name__ == "__main__":
    main()
