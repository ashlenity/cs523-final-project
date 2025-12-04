import os
from typing import List, Optional, Callable
from PIL import Image
from torch.utils.data import Dataset

VALID_EXTS = (".png", ".jpg", ".jpeg", ".bmp")

class HistoricalDataset(Dataset):
    """
    Very simple dataset:
    - Lists all images in a folder
    - Returns a transformed image (tensor) if a transform is provided
    """
    def __init__(self, root_dir: str, transform: Optional[Callable] = None):
        self.root_dir = root_dir
        self.transform = transform

        self.paths: List[str] = [
            os.path.join(root_dir, f)
            for f in os.listdir(root_dir)
            if f.lower().endswith(VALID_EXTS)
        ]
        if not self.paths:
            raise ValueError(f"No image files found in {root_dir}")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img_path = self.paths[idx]
        img = Image.open(img_path).convert("RGB")

        if self.transform is not None:
            img = self.transform(img)

        return img
