from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import torch
import io

device = "cuda" if torch.cuda.is_available() else "cpu"

processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
).to(device)


def analyze_image(image_bytes):
    """
    Generates image caption locally using BLIP.
    """
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    inputs = processor(image, return_tensors="pt").to(device)

    output = model.generate(**inputs)
    caption = processor.decode(output[0], skip_special_tokens=True)

    return {
        "product_name": caption,
        "category": "",
        "brand": "",
        "attributes": [],
        "visual_description": caption
    }