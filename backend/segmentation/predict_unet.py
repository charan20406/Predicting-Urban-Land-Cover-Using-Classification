import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os

# ===============================
# Load model (FIXED NAME)
# ===============================
model = load_model("models/urban_landcover_unet.h5", compile=False)

IMG_SIZE = 128

# ===============================
# Class color mapping
# ===============================
class_colors = {
    0: [0, 0, 0],         # background
    1: [0, 255, 0],       # vegetation
    2: [0, 255, 255],     # water
    3: [255, 0, 0],       # urban
    4: [255, 0, 255],     # road
    5: [255, 255, 0],     # barren
    6: [255, 255, 255]    # other
}

def mask_to_color(mask):
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)

    for cls, color in class_colors.items():
        color_mask[mask == cls] = color

    return color_mask


# ===============================
# MAIN FUNCTION
# ===============================
def segment_image(image_path):

    # Read image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Image not found or invalid")

    original = img.copy()

    # ===============================
    # Resize to model input
    # ===============================
    img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img_resized = img_resized / 255.0
    img_resized = np.expand_dims(img_resized, axis=0)

    # ===============================
    # Prediction
    # ===============================
    pred = model.predict(img_resized)
    pred_mask = np.argmax(pred, axis=-1)[0]

    # Debug info
    unique_classes = np.unique(pred_mask)
    print("Predicted classes:", unique_classes)

    # ===============================
    # Resize back to original size
    # ===============================
    pred_mask = cv2.resize(
        pred_mask.astype(np.uint8),
        (original.shape[1], original.shape[0]),
        interpolation=cv2.INTER_NEAREST
    )

    # ===============================
    # Convert to color mask
    # ===============================
    colored_mask = mask_to_color(pred_mask)

    # ===============================
    # Overlay (improved visibility)
    # ===============================
    overlay = cv2.addWeighted(original, 0.6, colored_mask, 0.4, 0)

    # ===============================
    # Save results
    # ===============================
    os.makedirs("output", exist_ok=True)

    filename = os.path.basename(image_path)

    # Save mask (optional)
    mask_path = os.path.join("output", "mask_" + filename)
    cv2.imwrite(mask_path, colored_mask)

    # 🔥 Save overlay as TIFF (for QGIS)
    tif_path = os.path.join("output", "segmented_output.tif")
    cv2.imwrite(tif_path, overlay)

    return tif_path