from __future__ import annotations

import argparse
from pathlib import Path

from src.data import extract_dataset, prepare_image_folders


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare CelebA small folders for PyTorch ImageFolder.")
    parser.add_argument("--zip", type=Path, required=True, help="Path to img_align_celeba_small.zip")
    parser.add_argument("--work-dir", type=Path, default=Path("data/raw"), help="Extraction directory")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"), help="Prepared ImageFolder directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = extract_dataset(args.zip, args.work_dir)
    prepare_image_folders(dataset_root, args.output_dir)
    print(f"Prepared dataset in {args.output_dir}")


if __name__ == "__main__":
    main()
