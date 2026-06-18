from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from src.model import SimpleCNN

CLASS_NAMES = ["male_attribute", "not_male_attribute"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict the CelebA Male attribute for one image.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(args.model, map_location=device)
    image_size = int(checkpoint.get("image_size", 64))

    model = SimpleCNN(image_size=image_size).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])

    image = Image.open(args.image).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(tensor)
        probabilities = torch.softmax(output, dim=1)[0]
        prediction = int(probabilities.argmax().item())

    print(f"Prediction: {CLASS_NAMES[prediction]}")
    print(f"Confidence: {probabilities[prediction].item():.4f}")


if __name__ == "__main__":
    main()
