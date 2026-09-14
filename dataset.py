import os

from PIL import Image

from torch.utils.data import Dataset

from preprocessing import get_face


class FaceCaptionDataset(Dataset):

    def __init__(
        self,
        dataframe,
        image_dir,
        processor,
        max_length=64
    ):

        self.dataframe = (
            dataframe
            .reset_index(drop=True)
        )

        self.image_dir = image_dir

        self.processor = processor

        self.max_length = max_length


    def __len__(self):

        return len(
            self.dataframe
        )


    def __getitem__(self, idx):

        row = self.dataframe.iloc[idx]


        # ========================================
        # Image path
        # ========================================

        image_path = os.path.join(
            self.image_dir,
            row["image"]
        )


        # ========================================
        # Load original image
        # ========================================

        image = Image.open(
            image_path
        ).convert("RGB")


        # ========================================
        # Detect and crop face
        # ========================================

        try:

            face = get_face(
                image
            )

        except ValueError:

            # If no face is detected,
            # use original image.

            face = image


        # ========================================
        # Create caption
        # ========================================

        caption = (
            f"face shape: {row['face_shape']}; "
            f"eye shape: {row['eye_shape']}; "
            f"nose shape: {row['nose_shape']}; "
            f"lip shape: {row['lip_shape']}"
        )


        # ========================================
        # BLIP processing
        # ========================================

        encoding = self.processor(
            images=face,
            text=caption,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )


        pixel_values = (
            encoding["pixel_values"]
            .squeeze(0)
        )

        input_ids = (
            encoding["input_ids"]
            .squeeze(0)
        )

        attention_mask = (
            encoding["attention_mask"]
            .squeeze(0)
        )


        # ========================================
        # Labels
        # ========================================

        labels = input_ids.clone()

        labels[
            labels ==
            self.processor.tokenizer.pad_token_id
        ] = -100


        return {
            "pixel_values": pixel_values,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }