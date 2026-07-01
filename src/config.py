import os
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
CACHE_DIR = DATA_DIR / "cache"
PREDICTIONS_DIR = DATA_DIR / "predictions"

CACHE_DB_PATH = CACHE_DIR / "data_cache.db"
LEDGER_PATH = PREDICTIONS_DIR / "ledger.jsonl"

# Ensure directories exist
for directory in [RAW_DATA_DIR, CACHE_DIR, PREDICTIONS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# API Configs
FOOTBALL_DATA_ORG_API_KEY = os.getenv("FOOTBALL_DATA_ORG_API_KEY", "")
FOOTBALL_DATA_ORG_BASE_URL = "https://api.football-data.org/v4"

# Model Hyperparameters
ELO_K_FACTOR_WORLD_CUP_KO = 60
ELO_K_FACTOR_WORLD_CUP_GS = 50
ELO_K_FACTOR_QUALIFIER = 40
ELO_K_FACTOR_FRIENDLY = 20

# Neutral ground Elo adjustment
ELO_NEUTRAL_GROUND_ADJUSTMENT = 30
ELO_HOST_NATION_BOOST = 40

# Dixon-Coles parameters
DC_TIME_DECAY_XI = 0.0019  # Exponential time-decay rate for weight

# Live Poller Configuration
POLLER_INTERVAL_SECONDS = 15
MOMENTUM_WINDOW_MINUTES = 5
MOMENTUM_THRESHOLD = 0.15
