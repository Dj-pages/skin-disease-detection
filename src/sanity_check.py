import cv2
import pandas as pd
import numpy as np
import albumentations as A
from pathlib import Path
from augmentation import train_transform

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR  = BASE_DIR / "augmentation_samples"
OUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_DIR / "unified_dataset.csv")

# Pick one image from each class
samples = df.groupby("label").first().reset_index()

for _, row in samples.iterrows():
    img = cv2.imread(row["image_path"])
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Save 5 augmented versions of each
    for i in range(5):
        augmented = train_transform(image=img)["image"]

        # Denormalize back to 0-255 for saving
        mean = np.array([0.485, 0.456, 0.406])
        std  = np.array([0.229, 0.224, 0.225])
        vis  = augmented.permute(1, 2, 0).numpy()
        vis  = (vis * std + mean) * 255
        vis  = vis.clip(0, 255).astype(np.uint8)
        vis  = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)

        fname = f"{row['label']}_aug{i+1}.jpg"
        cv2.imwrite(str(OUT_DIR / fname), vis)
        print(f"Saved {fname}")

print(f"\nAll samples saved to {OUT_DIR}")
