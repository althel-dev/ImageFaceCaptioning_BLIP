from PIL import Image

from transformers import (
    BlipProcessor,
    BlipForConditionalGeneration
)

from preprocessing import get_face


# ============================================
# Configuration
# ============================================

MODEL_PATH = "./face-blip"

IMAGE_PATH = "dataset/images/face001.jpg"


# ============================================
# Load model
# ============================================

processor = BlipProcessor.from_pretrained(
    MODEL_PATH
)

model = BlipForConditionalGeneration.from_pretrained(
    MODEL_PATH
)


# ============================================
# Load image
# ============================================

image = Image.open(
    IMAGE_PATH
).convert("RGB")


# ============================================
# Detect face
# ============================================

face = get_face(
    image
)


# ============================================
# Process face
# ============================================

inputs = processor(
    images=face,
    return_tensors="pt"
)


# ============================================
# Generate caption
# ============================================

outputs = model.generate(

    **inputs,

    max_new_tokens=50,

    num_beams=5
)


# ============================================
# Decode
# ============================================

caption = processor.decode(
    outputs[0],
    skip_special_tokens=True
)


# ============================================
# Print
# ============================================

print()
print("Input:")
print(IMAGE_PATH)

print()

print("Detected face caption:")
print(caption)