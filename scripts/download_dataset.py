import os
import sys
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DATASET = "andy8744/udacity-self-driving-car-behavioural-cloning"


def find_kaggle_credentials() -> bool:
    if os.environ.get("KAGGLE_API_TOKEN"):
        return True

    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True

    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    kaggle_access_token = Path.home() / ".kaggle" / "access_token"
    return kaggle_json.exists() or kaggle_access_token.exists()


def ensure_data_dir() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def download_dataset() -> None:
    if not find_kaggle_credentials():
        raise RuntimeError(
            "Kaggle credentials not found. Set KAGGLE_API_TOKEN, create ~/.kaggle/access_token, "
            "create ~/.kaggle/kaggle.json, or set KAGGLE_USERNAME and KAGGLE_KEY."
        )

    api = KaggleApi()
    api.authenticate()
    print(f"Downloading dataset {DATASET} into {DATA_DIR}")
    api.dataset_download_files(
        DATASET,
        path=str(DATA_DIR),
        unzip=True,
        quiet=False,
    )
    print("Download complete.")
    print("Expected files:")
    print("  data/IMG/")
    print("  data/driving_log.csv")


if __name__ == "__main__":
    try:
        ensure_data_dir()
        download_dataset()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
