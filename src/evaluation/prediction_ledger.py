import json
from pathlib import Path
from typing import Dict, Any, List
from src.config import LEDGER_PATH

class PredictionLedger:
    """Manages an append-only JSONL ledger of match predictions and final score performance."""

    def __init__(self, ledger_path: Path = LEDGER_PATH):
        self.ledger_path = ledger_path
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)

    def log_record(self, record: Dict[str, Any]) -> None:
        """Appends a single prediction and outcome record to the ledger."""
        with open(self.ledger_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def load_records(self) -> List[Dict[str, Any]]:
        """Loads all logged records from the ledger."""
        if not self.ledger_path.exists():
            return []
        
        records = []
        with open(self.ledger_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line.strip()))
        return records

    def get_recent_performance(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Returns the last N logged records."""
        records = self.load_records()
        return records[-limit:]
