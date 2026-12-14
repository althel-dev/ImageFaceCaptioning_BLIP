from PIL import Image

from transformers import (
    BlipProcessor,
    BlipForConditionalGeneration
)

from preprocessing import get_face


MODEL_PATH = "./face-blip"

IMAGE_PATH = "dataset/images/face001.jpg"


processor = BlipProcessor.from_pretrained(
    MODEL_PATH
)

model = BlipForConditionalGeneration.from_pretrained(
    MODEL_PATH
)


image = Image.open(
    IMAGE_PATH
).convert("RGB")


face = get_face(
    image
)


inputs = processor(
    images=face,
    return_tensors="pt"
)


outputs = model.generate(

    **inputs,

    max_new_tokens=50,

    num_beams=5
)


caption = processor.decode(
    outputs[0],
    skip_special_tokens=True
)


print()
print("Input:")
print(IMAGE_PATH)

print()

print("Detected face caption:")
print(caption)
