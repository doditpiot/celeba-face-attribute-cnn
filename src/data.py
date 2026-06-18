from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

import pandas as pd
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


CLASS_DIRS = {
    1: "male_attribute",
    -1: "not_male_attribute",
}


def extract_dataset(zip_path: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(output_dir)
    return output_dir / "img_align_celeba_small"


def prepare_image_folders(dataset_root: Path, output_dir: Path) -> None:
    """Create ImageFolder-compatible train/test directories from CelebA attributes."""
    attributes_path = dataset_root / "list_attr_celeba_small.csv"
    images_dir = dataset_root / "img_align_celeba_small"

    if not attributes_path.exists():
        raise FileNotFoundError(f"Missing attributes file: {attributes_path}")
    if not images_dir.exists():
        raise FileNotFoundError(f"Missing image directory: {images_dir}")

    attributes = pd.read_csv(attributes_path)

    for split_name, eval_value in [("train", 0), ("test", 1)]:
        split_rows = attributes[attributes["Eval"] == eval_value]

        for label_value, class_dir in CLASS_DIRS.items():
            target_dir = output_dir / split_name / class_dir
            target_dir.mkdir(parents=True, exist_ok=True)

            rows = split_rows[split_rows["Male"] == label_value]
            for image_name in rows["image_id"]:
                source = images_dir / image_name
                target = target_dir / image_name
                if source.exists():
                    shutil.copyfile(source, target)


def build_dataloaders(data_dir: Path, image_size: int, batch_size: int) -> tuple[DataLoader, DataLoader]:
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])

    train_dataset = datasets.ImageFolder(data_dir / "train", transform=transform)
    test_dataset = datasets.ImageFolder(data_dir / "test", transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader
