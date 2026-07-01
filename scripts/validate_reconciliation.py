import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.data.reconciliation import DataReconciler, normalize_string
from src.data.collectors.fotmob_client import FotMobClient

def main():
    print("Testing string normalization...")
    v_raw = "Vinícius Júnior"
    v_norm = normalize_string(v_raw)
    print(f"  '{v_raw}' normalized -> '{v_norm}'")

    print("\nTesting team name reconciliation...")
    reconciler = DataReconciler()
    reconciler.register_teams(["USA", "Argentina", "Brazil", "South Korea", "Ivory Coast"])
    
    test_teams = ["United States", "US", "côte d'ivoire", "South Korea", "Argentina FC"]
    for t in test_teams:
        result = reconciler.reconcile_team(t)
        print(f"  '{t}' mapped to -> '{result}'")

    print("\nTesting player name reconciliation...")
    candidates = ["Lionel Messi", "Lautaro Martinez", "Angel Di Maria"]
    test_player = "L. Messi"
    result_player = reconciler.reconcile_player(test_player, candidates)
    print(f"  '{test_player}' mapped to -> '{result_player}'")

    print("\nTesting football-data.org API connection...")
    from src.data.collectors.football_data_org import FootballDataClient
    fd = FootballDataClient()
    try:
        # Fetch competitions list to verify client can parse JSON responses
        comps = fd.get_competitions()
        print(f"  Successfully fetched {len(comps)} competitions from football-data.org!")
    except Exception as e:
        print(f"  football-data.org failed: {e}")

if __name__ == "__main__":
    main()
