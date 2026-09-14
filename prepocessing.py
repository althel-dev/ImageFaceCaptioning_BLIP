import dlib
from PIL import Image


# ============================================
# Create Dlib face detector
# ============================================

detector = dlib.get_frontal_face_detector()


# ============================================
# Detect faces
# ============================================

def detect_faces(image):
    """
    Mendeteksi semua wajah pada sebuah gambar.

    Return:
        list of bounding boxes
    """

    # Convert PIL image → numpy array
    image_array = __import__("numpy").array(image)

    # Detect faces
    detections = detector(
        image_array,
        1
    )

    boxes = []

    for face in detections:

        x1 = face.left()
        y1 = face.top()
        x2 = face.right()
        y2 = face.bottom()

        boxes.append(
            (x1, y1, x2, y2)
        )

    return boxes


# ============================================
# Crop face
# ============================================

def crop_face(image, box, padding=20):

    x1, y1, x2, y2 = box

    width, height = image.size

    # Add padding
    x1 = max(0, x1 - padding)
    y1 = max(0, y1 - padding)

    x2 = min(width, x2 + padding)
    y2 = min(height, y2 + padding)

    face = image.crop(
        (x1, y1, x2, y2)
    )

    return face


# ============================================
# Get first face
# ============================================

def get_face(image):

    boxes = detect_faces(image)

    if len(boxes) == 0:

        raise ValueError(
            "No face detected."
        )

    # For now, use the first face
    face = crop_face(
        image,
        boxes[0]
    )

    return face