import os
import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils import shuffle
from joblib import dump
from skimage.feature import local_binary_pattern, hog

DATASET_PATH = "dataset/UCMerced_LandUse/Images"
IMG_SIZE = 64

classes = sorted(os.listdir(DATASET_PATH))

X = []
y = []

def extract_features(image):
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

    # Color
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

    # Edges
    edges = cv2.Canny(gray, 100, 200)
    edge_features = edges.flatten()[:300] / 255.0

    # HOG 🔥
    hog_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm='L2-Hys'
    )

    return np.hstack([hist, lbp_hist, edge_features, hog_features])


print("Loading dataset...")

for idx, cls in enumerate(classes):
    class_path = os.path.join(DATASET_PATH, cls)

    for img_name in os.listdir(class_path):
        img_path = os.path.join(class_path, img_name)

        image = cv2.imread(img_path)
        if image is None:
            continue

        features = extract_features(image)

        X.append(features)
        y.append(idx)

X = np.array(X)
y = np.array(y)

X, y = shuffle(X, y, random_state=42)

print("Training model...")

model = RandomForestClassifier(
    n_estimators=600,
    max_depth=35,
    min_samples_split=4,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

model.fit(X, y)

os.makedirs("models", exist_ok=True)
dump(model, "models/landuse_model.pkl")

print("✅ Model trained successfully!")