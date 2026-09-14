import pandas as pd

from sklearn.model_selection import train_test_split

from transformers import (
    BlipProcessor,
    BlipForConditionalGeneration,
    TrainingArguments,
    Trainer
)

from dataset import FaceCaptionDataset


# ============================================
# Configuration
# ============================================

MODEL_NAME = (
    "Salesforce/blip-image-captioning-base"
)

CSV_PATH = (
    "dataset/annotations.csv"
)

IMAGE_DIR = (
    "dataset/images"
)

OUTPUT_DIR = (
    "./face-blip"
)


# ============================================
# Load processor
# ============================================

print(
    "Loading BLIP processor..."
)

processor = BlipProcessor.from_pretrained(
    MODEL_NAME
)


# ============================================
# Load model
# ============================================

print(
    "Loading BLIP model..."
)

model = BlipForConditionalGeneration.from_pretrained(
    MODEL_NAME
)


# ============================================
# Load CSV
# ============================================

df = pd.read_csv(
    CSV_PATH
)


print(
    f"Total images: {len(df)}"
)


# ============================================
# Split dataset
# ============================================

train_df, temp_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42
)


print(
    f"Train: {len(train_df)}"
)

print(
    f"Validation: {len(val_df)}"
)

print(
    f"Test: {len(test_df)}"
)


# ============================================
# Create datasets
# ============================================

train_dataset = FaceCaptionDataset(
    train_df,
    IMAGE_DIR,
    processor
)

val_dataset = FaceCaptionDataset(
    val_df,
    IMAGE_DIR,
    processor
)


# ============================================
# Training arguments
# ============================================

training_args = TrainingArguments(

    output_dir=OUTPUT_DIR,

    num_train_epochs=5,

    per_device_train_batch_size=4,

    per_device_eval_batch_size=4,

    learning_rate=5e-5,

    weight_decay=0.01,

    logging_steps=10,

    save_strategy="epoch",

    eval_strategy="epoch",

    remove_unused_columns=False,

    fp16=True,

    save_total_limit=2
)


# ============================================
# Trainer
# ============================================

trainer = Trainer(

    model=model,

    args=training_args,

    train_dataset=train_dataset,

    eval_dataset=val_dataset
)


# ============================================
# Train
# ============================================

print(
    "\nStarting training...\n"
)

trainer.train()


# ============================================
# Save
# ============================================

trainer.save_model(
    OUTPUT_DIR
)

processor.save_pretrained(
    OUTPUT_DIR
)


print(
    "\nTraining finished!"
)

print(
    f"Model saved at: {OUTPUT_DIR}"
)