"""Train a CNN steering model and export PyTorch + ONNX artifacts.

Expected dataset:
  data/IMG/
  data/driving_log.csv

The script trains on center camera images and steering labels.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import models, transforms

from backend.config import DATA_DIR, IMAGE_SIZE, MODELS_DIR


STEERING_DEADZONE = 0.1  # Increased threshold to filter only strong turns (left/right curves)
SAMPLE_RANDOM_STATE = 42
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def discover_dataset_rows(data_dir: Path) -> pd.DataFrame:
    """Load one or more Udacity dataset folders under data/."""
    roots = []
    if (data_dir / "driving_log.csv").exists() and (data_dir / "IMG").exists():
        roots.append(data_dir)

    roots.extend(
        path
        for path in sorted(data_dir.iterdir())
        if path.is_dir() and (path / "driving_log.csv").exists() and (path / "IMG").exists()
    )
    if not roots:
        raise FileNotFoundError(
            "Dataset not found. Expected data/driving_log.csv and data/IMG/, "
            "or a subfolder under data/ containing driving_log.csv and IMG/."
        )

    frames = []
    for root in roots:
        rows = pd.read_csv(root / "driving_log.csv")
        if "center" not in rows.columns:
            rows.columns = [
                "center",
                "left",
                "right",
                "steering",
                "throttle",
                "brake",
                "speed",
            ][: len(rows.columns)]
        rows["_image_dir"] = str(root / "IMG")
        frames.append(rows)
        print(f"Loaded dataset {root} rows={len(rows)}")

    return pd.concat(frames, ignore_index=True)


class SteeringDataset(Dataset):
    """Udacity behavioral cloning dataset loader."""

    def __init__(
        self,
        csv_path: Path | None = None,
        image_dir: Path | None = None,
        max_samples: int | None = None,
        training: bool = True,
        rows: pd.DataFrame | None = None,
    ):
        self.image_dir = image_dir
        self.training = training
        if rows is not None:
            self.rows = rows.copy()
        elif csv_path is not None:
            self.rows = pd.read_csv(csv_path)
        else:
            raise ValueError("Either rows or csv_path must be provided.")

        if "center" not in self.rows.columns:
            self.rows.columns = [
                "center",
                "left",
                "right",
                "steering",
                "throttle",
                "brake",
                "speed",
            ][: len(self.rows.columns)]

        self.rows["steering"] = pd.to_numeric(self.rows["steering"], errors="coerce")
        self.rows = self.rows.dropna(subset=["center", "steering"])
        self.rows = self.rows[self.rows["steering"].abs() > STEERING_DEADZONE]
        left = self.rows[self.rows["steering"] < 0]
        right = self.rows[self.rows["steering"] > 0]
        min_len = min(len(left), len(right))
        if min_len == 0:
            raise ValueError(
                "Need both left and right steering samples after filtering. "
                f"Found left={len(left)} right={len(right)} with STEERING_DEADZONE={STEERING_DEADZONE}."
            )
        self.rows = pd.concat(
            [
                left.sample(min_len, random_state=SAMPLE_RANDOM_STATE),
                right.sample(min_len, random_state=SAMPLE_RANDOM_STATE),
            ]
        ).sample(frac=1.0, random_state=SAMPLE_RANDOM_STATE).reset_index(drop=True)
        if max_samples:
            self.rows = self.rows.head(max_samples)
        if self.rows.empty:
            raise ValueError(
                "No usable steering samples after filtering. "
                f"Lower STEERING_DEADZONE below {STEERING_DEADZONE} or check driving_log.csv."
            )

        base_transform = [
            transforms.ToPILImage(),
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        ]
        if training:
            self.transform = transforms.Compose(base_transform + [
                transforms.RandomRotation(10),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ])
        else:
            self.transform = transforms.Compose(base_transform + [
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ])

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows.iloc[index]
        image_path = self._resolve_image_path(row)
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        steering_value = float(row["steering"])
        if self.training and random.random() < 0.5:
            image = cv2.flip(image, 1)
            steering_value = -steering_value

        image = self.transform(image)
        steering = torch.tensor([steering_value], dtype=torch.float32)
        return image, steering

    def _resolve_image_path(self, row: pd.Series) -> Path:
        raw_path = str(row["center"])
        filename = Path(raw_path.strip()).name
        image_dir = Path(row["_image_dir"]) if "_image_dir" in row and pd.notna(row["_image_dir"]) else self.image_dir
        if image_dir is None:
            raise ValueError("Image directory is unknown for dataset row.")
        return Path(image_dir) / filename


class SteeringCNN(nn.Module):
    """ResNet18-based regression model for steering angle prediction."""

    def __init__(self):
        super().__init__()
        try:
            if hasattr(models, "ResNet18_Weights"):
                self.model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            else:
                self.model = models.resnet18(pretrained=True)
        except Exception as exc:
            print(f"Warning: pretrained ResNet18 weights unavailable ({exc}). Using random initialization.")
            try:
                self.model = models.resnet18(weights=None)
            except TypeError:
                self.model = models.resnet18(pretrained=False)

        in_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(in_features, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    rows = discover_dataset_rows(DATA_DIR)
    base_dataset = SteeringDataset(max_samples=args.max_samples, training=False, rows=rows)
    val_size = max(1, int(len(base_dataset) * 0.1))
    train_size = len(base_dataset) - val_size
    train_subset, val_subset = random_split(base_dataset, [train_size, val_size])
    train_rows = base_dataset.rows.iloc[list(train_subset.indices)].reset_index(drop=True)
    val_rows = base_dataset.rows.iloc[list(val_subset.indices)].reset_index(drop=True)
    train_dataset = SteeringDataset(training=True, rows=train_rows)
    val_dataset = SteeringDataset(training=False, rows=val_rows)

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    model = SteeringCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        for images, steering in train_loader:
            images = images.to(device)
            steering = steering.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(images), steering)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, steering in val_loader:
                images = images.to(device)
                steering = steering.to(device)
                val_loss += loss_fn(model(images), steering).item()

        print(
            f"epoch={epoch + 1} "
            f"train_loss={train_loss / max(len(train_loader), 1):.6f} "
            f"val_loss={val_loss / max(len(val_loader), 1):.6f}"
        )

    export_model(model)


def export_model(model: nn.Module) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    pth_path = MODELS_DIR / "model.pth"
    onnx_path = MODELS_DIR / "model.onnx"

    model = model.cpu().eval()
    torch.save(model.state_dict(), pth_path)

    dummy_input = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        input_names=["input"],
        output_names=["steering_angle"],
        dynamic_axes={"input": {0: "batch"}, "steering_angle": {0: "batch"}},
        opset_version=12,
        do_constant_folding=True,
        use_external_data_format=False,
    )

    print(f"saved {pth_path}")
    print(f"saved {onnx_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
