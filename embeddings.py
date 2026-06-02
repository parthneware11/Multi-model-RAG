from sentence_transformers import SentenceTransformer
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import torch
import torch.nn as nn
import numpy as np
import io

# -------------------------------------------------
# Device
# -------------------------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

# -------------------------------------------------
# Models
# -------------------------------------------------
text_model = SentenceTransformer("all-MiniLM-L6-v2")

clip_model = CLIPModel.from_pretrained(
    "openai/clip-vit-base-patch32"
).to(device)

clip_processor = CLIPProcessor.from_pretrained(
    "openai/clip-vit-base-patch32"
)

# -------------------------------------------------
# Projection Layer (512 -> 384)
# -------------------------------------------------
projection = nn.Linear(512, 384).to(device)

# -------------------------------------------------
# Text Embedding (384-d)
# -------------------------------------------------
def get_text_embedding(text):
    emb = text_model.encode(text)
    return np.array(emb)

# -------------------------------------------------
# Image Embedding (CLIP 512-d -> projected to 384-d)
# -------------------------------------------------
def get_image_embedding(image_bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    inputs = clip_processor(images=image, return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(device)

    with torch.no_grad():
        vision_outputs = clip_model.vision_model(pixel_values=pixel_values)
        pooled_output = vision_outputs.pooler_output
        image_features = clip_model.visual_projection(pooled_output)

        # Project 512 -> 384
        projected_features = projection(image_features)

    return projected_features.cpu().numpy()[0]

# -------------------------------------------------
# Combine (Weighted Fusion)
# -------------------------------------------------
def combine_embeddings(text_emb, image_emb):
    text_tensor = torch.tensor(text_emb).to(device)
    image_tensor = torch.tensor(image_emb).to(device)

    combined = (0.6 * text_tensor) + (0.4 * image_tensor)

    return combined.detach().cpu().numpy()