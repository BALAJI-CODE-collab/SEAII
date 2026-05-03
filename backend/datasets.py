"""Dataset size checks for backend readiness."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

try:
    from backend.config import DATA_DIR, MAX_DATASET_BYTES, MIN_DATASET_BYTES
except ModuleNotFoundError:
    from config import DATA_DIR, MAX_DATASET_BYTES, MIN_DATASET_BYTES


@dataclass(frozen=True)
class DatasetStatus:
    """Serializable dataset state for API responses."""

    path: str
    file_count: int
    total_bytes: int
    total_mb: float
    min_required_mb: int
    max_allowed_mb: int
    is_ready: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _iter_dataset_files(data_dir: Path):
    """Yield normal files from the dataset directory."""
    if not data_dir.exists():
        return

    for path in data_dir.rglob("*"):
        if path.is_file():
            yield path


def get_dataset_status(data_dir: Path = DATA_DIR) -> DatasetStatus:
    """Check whether local backend datasets are between 500 MB and 800 MB."""
    files = list(_iter_dataset_files(data_dir) or [])
    total_bytes = sum(path.stat().st_size for path in files)
    total_mb = round(total_bytes / (1024 * 1024), 2)

    if total_bytes < MIN_DATASET_BYTES:
        message = "Dataset is below the required 500 MB minimum."
        is_ready = False
    elif total_bytes > MAX_DATASET_BYTES:
        message = "Dataset is above the allowed 800 MB maximum."
        is_ready = False
    else:
        message = "Dataset size is within the required 500 MB to 800 MB range."
        is_ready = True

    return DatasetStatus(
        path=str(data_dir),
        file_count=len(files),
        total_bytes=total_bytes,
        total_mb=total_mb,
        min_required_mb=500,
        max_allowed_mb=800,
        is_ready=is_ready,
        message=message,
    )
