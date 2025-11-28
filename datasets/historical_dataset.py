import os
from PIL import Image
from torch.utils.data import Dataset

class HistoricalDataset(Dataset):
    def __init__(self, folder):
        self.paths = [
            os.path.join(folder, f) for f in os.listdir(folder)
            if f.lower().endswith(('.png','.jpg','.jpeg'))
        ]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return img
