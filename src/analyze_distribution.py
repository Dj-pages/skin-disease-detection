import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

df = pd.read_csv(DATA_DIR / "unified_dataset.csv")

print(f"Total samples : {len(df)}")
print(f"\n=== Class Distribution ===")
print(df['label'].value_counts())

print(f"\n=== Source Distribution ===")
print(df['source'].value_counts())

print(f"\n=== Missing Values ===")
print(df.isnull().sum())

# Calculate class weights
class_counts = df['label'].value_counts()
total = len(df)
num_classes = len(class_counts)
class_weights = total / (num_classes * class_counts)

print(f"\n=== Class Weights (for loss function) ===")
print(class_weights.round(4))

# Save weights
class_weights.to_csv(DATA_DIR / "class_weights.csv")
print("\nSaved → data/class_weights.csv")
