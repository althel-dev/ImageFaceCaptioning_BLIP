# Face Image Caption

A face-focused image-captioning project that combines:

- **DLIB** to detect and crop a face from an input image;
- **Salesforce BLIP** (`blip-image-captioning-base`) to learn facial attribute captions;
- **Hugging Face Transformers** and **Trainer** to fine-tune and run the model.

The training dataset describes facial attributes as face shape, eye shape, nose shape, and lip shape. The project generates a caption such as:

```text
face shape: oval; eye shape: round; nose shape: narrow; lip shape: full
```

> The current `dataset/annotations.csv` is only a placeholder. Add real training rows and matching images before training.

## Model-building process

```text
Face images
    |
    v
DLIB face detection
    |
    v
Crop the first detected face (+20 px padding)
    |
    v
BLIP processor (resize, normalize, and tokenize)
    |
    v
Fine-tuned BLIP image-captioning model
    |
    v
Generated facial-attribute caption
```

### 1. Prepare the dataset

Place training images in `dataset/images/` and define their attributes in `dataset/annotations.csv`.

The annotation file must use these columns:

```csv
image,face_shape,eye_shape,nose_shape,lip_shape
face001.jpg,oval,round,narrow,full
face002.jpg,round,almond,wide,thin
```

- `image`: filename inside `dataset/images/`
- `face_shape`: face-structure label
- `eye_shape`: eye-structure label
- `nose_shape`: nose-structure label
- `lip_shape`: lip-structure label

The repository's `dataset/face_mbg/` directory contains sample face images, but they are not referenced by the current annotation placeholder.

### 2. Detect and crop faces

`prepocessing.py` uses DLIB's frontal-face detector:

1. Convert the PIL image to a NumPy array.
2. Run `dlib.get_frontal_face_detector()`.
3. Obtain the first detected face bounding box.
4. Expand the box by 20 pixels on each side.
5. Crop the face and return it as a PIL image.

If no face is detected during training, `dataset.py` falls back to the complete original image. During inference, `prepocessing.py` raises `ValueError("No face detected.")`.

> DLIB currently provides face detection in this implementation. It does not yet load a 68-point landmark predictor or generate attributes from individual landmarks.

### 3. Build training examples

`dataset.py` creates `FaceCaptionDataset`, a PyTorch dataset that:

- reads each CSV row;
- opens `dataset/images/<image>`;
- detects and crops the face;
- formats the label from `face_shape`, `eye_shape`, `nose_shape`, and `lip_shape`;
- processes the face and text with the BLIP processor;
- replaces padding token IDs with `-100` in labels; and
- returns `pixel_values`, `input_ids`, `attention_mask`, and `labels`.

### 4. Split and fine-tune

`train.py` performs the following steps:

1. Load `Salesforce/blip-image-captioning-base`.
2. Split annotations 80% for training and 20% for validation/test.
3. Split the remaining 20% equally into validation and test sets.
4. Train for 5 epochs with a batch size of 4.
5. Use learning rate `5e-5` and weight decay `0.01`.
6. Save checkpoints and the final model in `./face-blip`.

The resulting directory contains both the fine-tuned model and saved BLIP processor.

## Installation

### Requirements

- Python 3
- PyTorch
- A CUDA-capable GPU is recommended because training enables FP16
- CMake and a C++ build environment may be required to install `dlib`

```bash
git clone https://github.com/althel-dev/FaceCaption_BLIP-DLIB.git
cd FaceCaption_BLIP-DLIB

python -m venv .venv
source .venv/bin/activate        # Linux/macOS
# .venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

## Train the model

Prepare `dataset/annotations.csv` and `dataset/images/`, then run:

```bash
python train.py
```

The model and processor are saved to:

```text
./face-blip/
```

Training with the placeholder annotation file will not produce a meaningful model.

## Run inference

`inference.py` expects:

- a trained model in `./face-blip`;
- an input image at `dataset/images/face001.jpg`; and
- the face-preprocessing module under the expected import name.

After creating the required directories and files, run:

```bash
python inference.py
```

Inference loads the fine-tuned processor and model, detects and crops the face, generates up to 50 new tokens with 5-beam search, decodes the result, and prints the caption.

### Known filename mismatch

The repository file is named `prepocessing.py`, but `dataset.py` and `inference.py` import `preprocessing`. If importing the module fails, rename it to `preprocessing.py`:

```bash
mv prepocessing.py preprocessing.py
```

On Windows:

```powershell
Rename-Item prepocessing.py preprocessing.py
```

Then update the inference configuration if needed:

```python
MODEL_PATH = "./face-blip"
IMAGE_PATH = "dataset/images/face001.jpg"
```

## Repository structure

```text
FaceCaption_BLIP-DLIB/
├── prepocessing.py       # DLIB face detection and cropping
├── dataset.py            # PyTorch dataset and BLIP encoding
├── train.py              # Dataset split and BLIP fine-tuning
├── inference.py          # Face-caption generation
├── requirements.txt      # Python dependencies
├── dataset/
│   ├── annotations.csv   # Training metadata (currently a placeholder)
│   ├── images/           # Training and inference images
│   └── face_mbg/         # Additional sample JPG images
└── models/               # Optional location for saved model assets
```

## Limitations

- Dataset annotations are incomplete.
- The preprocessing filename does not match code imports.
- `face001.jpg` and the other referenced training images may not exist.
- Training uses FP16 and assumes compatible CUDA/PyTorch support.
- The test split is created but not evaluated in `train.py`.
- DLIB face landmarks are not currently used, despite the project description mentioning landmarks.
