import sys
import json
import base64
import numpy as np
import torch
import torch.nn as nn
import cv2
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from transformers import AutoProcessor, AutoModel
from PIL import Image
import io

BASE_DIR   = Path(__file__).resolve().parent.parent
MODEL_DIR  = BASE_DIR / "models"

# ── Model Architecture (must match training) ─────────────────────────────────
class MetadataEncoder(nn.Module):
    def __init__(self, input_dim=5, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, hidden_dim), nn.ReLU(), nn.Dropout(0.3),
        )
    def forward(self, x):
        return self.net(x)

class VisualEncoder(nn.Module):
    def __init__(self, input_dim=768, hidden_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512), nn.ReLU(), nn.Dropout(0.3),
        )
    def forward(self, x):
        return self.net(x)

class DualEncoderClassifier(nn.Module):
    def __init__(self, num_classes=8):
        super().__init__()
        self.visual_encoder   = VisualEncoder()
        self.metadata_encoder = MetadataEncoder()
        self.classifier = nn.Sequential(
            nn.Linear(640, 256), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )
    def forward(self, visual_emb, metadata):
        v = self.visual_encoder(visual_emb)
        m = self.metadata_encoder(metadata)
        return self.classifier(torch.cat([v, m], dim=1))

# ── Load artifacts ────────────────────────────────────────────────────────────
print("Loading model...")
device    = torch.device("cpu")
model     = DualEncoderClassifier(num_classes=8)
model.load_state_dict(torch.load(MODEL_DIR / "best_model.pth", map_location=device))
model.eval()

classes   = np.load(MODEL_DIR / "label_classes.npy", allow_pickle=True)
meta_maps = json.load(open(MODEL_DIR / "meta_maps.json"))

print("Loading DINOv2...")
dino_processor = AutoProcessor.from_pretrained("facebook/dinov2-base")
dino_model     = AutoModel.from_pretrained("facebook/dinov2-base", output_attentions=True)
dino_model.eval()
print("Ready.")

# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(title="Skin Disease Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

def preprocess_metadata(age, sex, site, fitzpatrick, diameter):
    age_norm  = (age - meta_maps["age_mean"])  / (meta_maps["age_std"]  + 1e-8)
    diam_norm = (diameter - meta_maps["diam_mean"]) / (meta_maps["diam_std"] + 1e-8)
    sex_enc   = meta_maps["sex_map"].get(sex, 2.0)
    site_enc  = meta_maps["site_map"].get(site, len(meta_maps["site_map"]))
    fitz_norm = (fitzpatrick - meta_maps["fitz_mean"]) / (meta_maps["fitz_std"] + 1e-8)
    return torch.tensor([[age_norm, diam_norm, sex_enc, site_enc, fitz_norm]], dtype=torch.float32)

def get_attention_heatmap(img_rgb):
    inputs  = dino_processor(images=img_rgb, return_tensors="pt")
    with torch.no_grad():
        outputs = dino_model(**inputs, output_attentions=True)
    attentions  = outputs.attentions[-1]
    att_map     = attentions[0].mean(0)[0, 1:]
    num_patches = int(att_map.shape[0] ** 0.5)
    att_map     = att_map.reshape(num_patches, num_patches).numpy()
    att_map     = (att_map - att_map.min()) / (att_map.max() - att_map.min())
    att_map     = cv2.resize(att_map, (224, 224))
    heatmap     = cv2.applyColorMap((att_map * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap     = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay     = cv2.addWeighted(img_rgb, 0.6, heatmap, 0.4, 0)
    _, buf      = cv2.imencode(".jpg", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    return base64.b64encode(buf).decode("utf-8")

@app.get("/")
def root():
    return {"status": "ok", "message": "Skin Disease Detection API"}

@app.post("/predict")
async def predict(
    file:        UploadFile = File(...),
    age:         float = Form(45.0),
    sex:         str   = Form("male"),
    site:        str   = Form("back"),
    fitzpatrick: float = Form(0.0),
    diameter:    float = Form(0.0),
):
    # Read image
    contents = await file.read()
    img      = Image.open(io.BytesIO(contents)).convert("RGB")
    img      = np.array(img)
    img      = cv2.resize(img, (224, 224))

    # Extract embedding
    inputs = dino_processor(images=img, return_tensors="pt")
    with torch.no_grad():
        dino_out  = dino_model(**inputs)
        embedding = dino_out.last_hidden_state[:, 0, :]

    # Predict
    meta    = preprocess_metadata(age, sex, site, fitzpatrick, diameter)
    with torch.no_grad():
        logits  = model(embedding, meta)
        probs   = torch.softmax(logits, dim=1).numpy()[0]

    pred_idx   = probs.argmax()
    pred_label = classes[pred_idx]
    confidence = float(probs[pred_idx])
    CONFIDENCE_THRESHOLD = 0.40
    if confidence < CONFIDENCE_THRESHOLD:
        return {
            "prediction":    "uncertain",
            "confidence":    round(confidence, 4),
            "probabilities": {
                cls: round(float(p), 4)
                for cls, p in zip(classes, probs)
            },
            "heatmap_base64": None,
            "error": f"Low confidence ({confidence:.1%}) — please upload a clear skin lesion image."
        }
    # Attention heatmap
    heatmap_b64 = get_attention_heatmap(img)

    return {
        "prediction":   pred_label,
        "confidence":   round(confidence, 4),
        "probabilities": {
            cls: round(float(p), 4)
            for cls, p in zip(classes, probs)
        },
        "heatmap_base64": heatmap_b64
    }
