# train.py
import os
import yaml
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from src.datasets.historical_dataset import HistoricalDataset

def load_config(path: str = "config.yaml") -> dict:
    """Load YAML config file."""
    with open(path, "r") as f:
        return yaml.safe_load(f)

def create_dataloaders(config: dict):
    """Create train dataloader with basic transforms."""
    data_dir = config["data_dir"]
    batch_size = config.get("batch_size", 4)
    num_workers = config.get("num_workers", 0)  # 0 is safest on macOS
    image_size = config.get("image_size", 256)

    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),            # [0, 1], shape [C, H, W]
    ])

    dataset = HistoricalDataset(data_dir, transform=transform)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    return loader

def main():
    print("🚀 CS523 Fusion-Aware Stylization — Training Entry Point")

    config = load_config()
    print("Loaded config:")
    print(config)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    train_loader = create_dataloaders(config)
    print(f"Train loader ready with {len(train_loader.dataset)} images.") # type: ignore

    num_epochs = config.get("num_epochs", 1)
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        for i, batch in enumerate(train_loader):
            batch = batch.to(device)     # [B, C, H, W]
            if i == 0:
                print("Batch shape:", batch.shape)
        print("Epoch completed ✅")

    print("Done.")

if __name__ == "__main__":
    main()