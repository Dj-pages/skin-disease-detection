import pandas as pd
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR/"data"
HAM_DIR = DATA_DIR / "data1"
PAD_DIR = DATA_DIR / "data2"

HAM_META = HAM_DIR / "HAM10000_metadata.csv"
PAD_META = PAD_DIR / "metadata.csv"

HAM_IMG_DIR = [HAM_DIR / "ham10000_images_part_1", HAM_DIR / "ham10000_images_part_2"]
PAD_IMG_DIR = [PAD_DIR / "images/imgs_part_1", PAD_DIR / "images/imgs_part_2", PAD_DIR / "images/imgs_part_3"]

def build_ham_df():
    df = pd.read_csv(HAM_META)
    img_lookup = {}
    for img_dir in HAM_IMG_DIR:
        for p in img_dir.glob("*.jpg"):
            img_lookup[p.stem] = str(p)
    df["image_path"] = df["image_id"].map(img_lookup)

    df = df.rename(columns={
        "dx": "label",
        "localization" : "anatomical_site",
        "sex" : "sex",
        "age" : "age",
        "lesion_id" : "patient_id",
    })
    df["fitzpatrick"] = float("nan")
    df["diameter"]    = float("nan")
    df["source"]      = "ham10000"
    return df[["image_path", "label", "source", "patient_id", "age", "sex", "anatomical_site", "fitzpatrick", "diameter"]]

def build_pad_df():
    df = pd.read_csv(PAD_META)

    # Build lookup across all 3 image subfolders
    img_lookup = {}
    for img_dir in PAD_IMG_DIR:
        for p in img_dir.glob("*.png"):
            img_lookup[p.name] = str(p)   # p.name keeps the .png extension

    df["image_path"] = df["img_id"].map(img_lookup)

    df = df.rename(columns={
        "diagnostic":  "label",
        "region":      "anatomical_site",
        "gender":      "sex",
        "age":         "age",
        "fitspatrick": "fitzpatrick",
        "diameter_1":  "diameter",
        "patient_id":  "patient_id",
    })

    df["source"] = "pad_ufes"

    return df[["image_path", "label", "source", "patient_id", "age", "sex", "anatomical_site", "fitzpatrick", "diameter"]]

LABEL_MAP = {
    # HAM10000 → unified name
    "nv":    "nevus",
    "mel":   "melanoma",
    "bkl":   "benign_keratosis",
    "bcc":   "basal_cell_carcinoma",
    "akiec": "actinic_keratosis",
    "vasc":  "vascular",
    "df":    "dermatofibroma",
    # PAD-UFES-20 → unified name
    "NEV":   "nevus",
    "MEL":   "melanoma",
    "SEK":   "benign_keratosis",
    "BCC":   "basal_cell_carcinoma",
    "ACK":   "actinic_keratosis",
    "SCC":   "squamous_cell_carcinoma",
}

def build_unified_df():
    ham = build_ham_df()
    pad = build_pad_df()

    df = pd.concat([ham, pad], ignore_index=True)
    df["label"] = df["label"].map(LABEL_MAP)

    # Drop rows where image file doesn't actually exist on disk
    df = df[df["image_path"].notna()]
    df = df[df["image_path"].apply(os.path.exists)]
    df = df.reset_index(drop=True)

    return df

if __name__ == "__main__":
    df = build_unified_df()

    print(f"\nTotal samples : {len(df)}")
    print(f"Missing images: {df['image_path'].isna().sum()}")
    print(f"\nClass distribution:\n{df['label'].value_counts()}")
    print(f"\nSources:\n{df['source'].value_counts()}")
    print(f"\nSample rows:")
    print(df.head(3).to_string())

    # Save it — you'll load this in every future step
    df.to_csv(DATA_DIR / "unified_dataset.csv", index=False)
    print("\nSaved → data/unified_dataset.csv")
