# train.py
import yaml
import torch
from datasets.historical_dataset import HistoricalDataset

def load_config(path="config.yaml"):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def main():
    print("🚀 Fusion-Aware Stylization Project Started!")
    config = load_config()
    print("Loaded config:", config)

    dataset = HistoricalDataset(config['data_dir'])
    print("Dataset size:", len(dataset))

if __name__ == "__main__":
    main()

