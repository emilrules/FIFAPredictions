import sys
import httpx
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.config import RAW_DATA_DIR

def download_file(url: str, output_path: Path):
    print(f"Downloading from {url}...")
    with httpx.Client() as client:
        response = client.get(url, timeout=30.0)
        response.raise_for_status()
        with open(output_path, "wb") as f:
            f.write(response.content)
    print(f"Saved to {output_path} ({len(response.content)} bytes).")

def main():
    print("Starting historical data collection...")
    # Standard international results CSV updated daily by martj42 on GitHub
    results_url = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
    output_csv = RAW_DATA_DIR / "results.csv"
    
    try:
        download_file(results_url, output_csv)
        print("Historical dataset successfully downloaded.")
    except Exception as e:
        print(f"Error downloading dataset: {e}")

if __name__ == "__main__":
    main()
