import cv2
import numpy as np
import sys
from joblib import load
from skimage.feature import local_binary_pattern, hog
from collections import Counter
import os
import rasterio
from rasterio.transform import from_origin

# ================= CONFIG =================
IMG_SIZE = 64
PATCH_SIZE = 128   # 🔥 Increased for speed

MODEL_PATH = "models/landuse_model.pkl"
INPUT_IMAGE = sys.argv[1]
MODE = sys.argv[2] if len(sys.argv) > 2 else "classification"

classes = [
    'agricultural','airplane','baseballdiamond','beach','buildings',
    'chaparral','denseresidential','forest','freeway','golfcourse',
    'harbor','intersection','mediumresidential','mobilehomepark',
    'overpass','parkinglot','river','runway','sparseresidential',
    'storagetanks','tenniscourt'
]

model = load(MODEL_PATH)

# ================= FEATURE EXTRACTION =================
def extract_features(image, use_hog=True):
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

    # Color histogram
    hist = cv2.calcHist([image], [0,1,2], None, [8,8,8],
                        [0,256,0,256,0,256])
    hist = cv2.normalize(hist, hist).flatten()

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # LBP
    lbp = local_binary_pattern(gray, 24, 3, method="uniform")
    lbp_hist, _ = np.histogram(lbp.ravel(),
                               bins=np.arange(0, 27),
                               range=(0, 26))
    lbp_hist = lbp_hist.astype("float")
    lbp_hist /= (lbp_hist.sum() + 1e-6)

    # Edge features
    edges = cv2.Canny(gray, 100, 200)
    edge_features = edges.flatten()[:300] / 255.0

    features = [hist, lbp_hist, edge_features]

    # 🔥 Use HOG only for classification mode
    if use_hog:
        hog_features = hog(
            gray,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm='L2-Hys'
        )
        features.append(hog_features)

    return np.hstack(features)

# ================= LOAD IMAGE =================
image = cv2.imread(INPUT_IMAGE)

if image is None:
    print("error")
    sys.exit()

# 🔥 Resize for faster processing (only satellite)
if MODE == "satellite":
    image = cv2.resize(image, (512, 512))

h, w, _ = image.shape
rows = h // PATCH_SIZE
cols = w // PATCH_SIZE

predictions = []

np.random.seed(42)
colors = np.random.randint(0, 255, size=(len(classes), 3))

output_img = np.zeros_like(image)

# ================= PATCH PROCESSING =================
for i in range(rows):
    for j in range(cols):
        patch = image[i*PATCH_SIZE:(i+1)*PATCH_SIZE,
                      j*PATCH_SIZE:(j+1)*PATCH_SIZE]

        # 🔥 Skip HOG in satellite mode
        use_hog = True if MODE == "classification" else False

        features = extract_features(patch, use_hog)
        pred = model.predict([features])[0]

        predictions.append(pred)

        output_img[i*PATCH_SIZE:(i+1)*PATCH_SIZE,
                   j*PATCH_SIZE:(j+1)*PATCH_SIZE] = colors[pred]

# ================= FINAL CLASS =================
counter = Counter(predictions)
final_class = counter.most_common(1)[0][0]

# ================= SAVE QGIS OUTPUT =================
if MODE == "satellite":
    os.makedirs("output", exist_ok=True)

    transform = from_origin(78.3, 17.5, 0.001, 0.001)

    with rasterio.open(
        "output/classified_map.tif",
        'w',
        driver='GTiff',
        height=output_img.shape[0],
        width=output_img.shape[1],
        count=3,
        dtype=output_img.dtype,
        transform=transform
    ) as dst:
        for i in range(3):
            dst.write(output_img[:,:,i], i+1)

# ================= OUTPUT =================
if MODE == "classification":
    sys.stdout.write(classes[final_class])
else:
    sys.stdout.write("Satellite Processing Done")

sys.stdout.flush()