import os
import shutil
import random
from pathlib import Path

# =========================
# Config
# =========================

DATASET_ROOT = "/mnt/d/datasets/WebSight/v0.2"
OUTPUT_ROOT = "/mnt/d/datasets/WebSight/v0.2_split"
TRAIN_RATIO = 0.8
RANDOM_SEED = 42

# =========================
# Main
# =========================

def main():
    # Set random seed for reproducibility
    random.seed(RANDOM_SEED)

    # Find all parquet files
    parquet_files = sorted(Path(DATASET_ROOT).glob("*.parquet"))
    print(f"Found {len(parquet_files)} parquet files under: {DATASET_ROOT}")

    if not parquet_files:
        print("No parquet files found!")
        return

    # Shuffle files
    random.shuffle(parquet_files)

    # Split into train and test
    split_idx = int(len(parquet_files) * TRAIN_RATIO)
    train_files = parquet_files[:split_idx]
    test_files = parquet_files[split_idx:]

    print(f"Train set: {len(train_files)} files ({len(train_files)/len(parquet_files):.1%})")
    print(f"Test set:  {len(test_files)} files ({len(test_files)/len(parquet_files):.1%})")

    # Create output directories
    train_dir = Path(OUTPUT_ROOT) / "train"
    test_dir = Path(OUTPUT_ROOT) / "test"

    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    # Copy files
    print("\nCopying train files...")
    for f in train_files:
        shutil.copy2(f, train_dir / f.name)

    print("Copying test files...")
    for f in test_files:
        shutil.copy2(f, test_dir / f.name)

    print(f"\nDone! Split dataset saved to: {OUTPUT_ROOT}")
    print(f"  - Train: {train_dir}")
    print(f"  - Test:  {test_dir}")


if __name__ == "__main__":
    main()
