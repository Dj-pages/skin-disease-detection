import numpy as np
import pandas as pd
import cv2
import tensorflow as tf
from pathlib import Path
from tqdm import tqdm
from huggingface_hub import snapshot_download

# --- Configuration ---
BASE_DIR    = Path(__file__).resolve().parent.parent
DATA_DIR    = BASE_DIR / "data"
EMBED_DIR   = BASE_DIR / "embeddings"
EMBED_DIR.mkdir(exist_ok=True)

BATCH_SIZE  = 16   # safe for 16GB RAM on CPU

# --- Model Loading ---
print("Loading Derm Foundation model via TensorFlow...")
model_path = snapshot_download("google/derm-foundation")
loaded_model = tf.saved_model.load(model_path)
infer = loaded_model.signatures["serving_default"]
print("Model loaded.")

# --- Data Loading ---
df = pd.read_csv(DATA_DIR / "unified_dataset.csv")
print(f"Total images to process: {len(df)}")

all_embeddings = []
failed_indices = []

# --- Processing Loop ---
for i in tqdm(range(0, len(df), BATCH_SIZE), desc="Extracting embeddings"):
    batch = df.iloc[i : i + BATCH_SIZE]
    input_tensors = []

    for idx, row in batch.iterrows():
        img_path = str(row["image_path"])
        img = cv2.imread(img_path)
        
        if img is None:
            print(f"Warning: could not read {img_path}")
            failed_indices.append(idx)
            # Create a blank image to keep alignment with the CSV rows
            img = np.zeros((448, 448, 3), dtype=np.uint8) 
        
        # Derm Foundation performs best at 448x448 resolution
        img = cv2.resize(img, (448, 448))
        
        # Encode image to PNG bytes
        success, encoded_img = cv2.imencode('.png', img)
        if not success:
            print(f"Warning: Failed to encode image at index {idx}")
            continue
            
        image_bytes = encoded_img.tobytes()

        # Wrap the bytes in a TensorFlow Example protocol buffer
        example = tf.train.Example(features=tf.train.Features(
            feature={'image/encoded': tf.train.Feature(
                bytes_list=tf.train.BytesList(value=[image_bytes]))
            })).SerializeToString()

        input_tensors.append(example)

    # Convert batch list to a 1D string tensor
    batch_tensor = tf.constant(input_tensors, dtype=tf.string)

    # Run Inference
    outputs = infer(inputs=batch_tensor)

    # Extract the 6144-dimensional embeddings and append
    embeddings = outputs['embedding'].numpy()
    all_embeddings.append(embeddings)

# --- Save Results ---
if all_embeddings:
    all_embeddings = np.vstack(all_embeddings)
    print(f"\nEmbedding matrix shape: {all_embeddings.shape}")

    np.save(EMBED_DIR / "derm_embeddings.npy", all_embeddings)
    print(f"Saved → {EMBED_DIR}/derm_embeddings.npy")
else:
    print("\nNo embeddings were generated.")

if failed_indices:
    print(f"\nFailed to read {len(failed_indices)} images at indices: {failed_indices}")
