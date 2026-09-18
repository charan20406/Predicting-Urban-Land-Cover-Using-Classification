import os
import cv2
import numpy as np
from skimage.feature import local_binary_pattern
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

# PARAMETERS
DATASET_PATH = "dataset/UCMerced_LandUse/Images"
IMG_SIZE = 128
LBP_POINTS = 24
LBP_RADIUS = 3

def extract_features(image):
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

    # Color Histogram
    hist = cv2.calcHist([image], [0, 1, 2], None, [8, 8, 8],
                        [0, 256, 0, 256, 0, 256])
    hist = cv2.normalize(hist, hist).flatten()

    # LBP
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lbp = local_binary_pattern(gray, LBP_POINTS, LBP_RADIUS, method="uniform")
    lbp_hist, _ = np.histogram(
        lbp.ravel(),
        bins=np.arange(0, LBP_POINTS + 3),
        range=(0, LBP_POINTS + 2)
    )
    lbp_hist = lbp_hist.astype("float")
    lbp_hist /= (lbp_hist.sum() + 1e-6)

    return np.hstack([hist, lbp_hist])

def load_dataset():
    X = []
    y = []
    labels = os.listdir(DATASET_PATH)

    for label_id, label in enumerate(labels):
        folder = os.path.join(DATASET_PATH, label)

        for file in os.listdir(folder):
            img_path = os.path.join(folder, file)
            image = cv2.imread(img_path)

            if image is None:
                continue

            features = extract_features(image)
            X.append(features)
            y.append(label_id)

    return np.array(X), np.array(y)

print("Loading dataset...")
X, y = load_dataset()

print("Dataset loaded successfully!")
print("Feature shape:", X.shape)
print("Labels shape:", y.shape)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# Model
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=25,
    random_state=42,
    n_jobs=-1
)

print("\nTraining Random Forest model...")
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluation
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy * 100, "%")
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# Save model
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/landuse_model.pkl")
print("\nModel saved at models/landuse_model.pkl")