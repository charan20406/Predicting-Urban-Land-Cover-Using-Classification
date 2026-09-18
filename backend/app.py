from flask import Flask, render_template, request
import os
import cv2
import subprocess
from segmentation.predict_unet import segment_image

app = Flask(__name__)

# ===============================
# Folders
# ===============================
UPLOAD_FOLDER = os.path.join("static", "uploads")
RESULT_FOLDER = os.path.join("static", "results")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# Absolute path to Python executable in your venv
VENV_PYTHON = r"E:\Urban_Land_cover_using_Classification\backend\.venv\Scripts\python.exe"
# Absolute path to predict.py
PREDICT_FILE = os.path.join(os.getcwd(), "predict.py")

# ===============================
# ROUTES
# ===============================

@app.route('/')
def home():
    return render_template("index.html")


@app.route('/classification')
def classification():
    return render_template("classification.html")


@app.route('/satellite')
def satellite():
    return render_template("satellite.html")


@app.route('/segmentation')
def segmentation_page():
    return render_template("satellite.html")  # same page used for segmentation input


# ===============================
# CLASSIFICATION MODE
# ===============================

@app.route('/predict_classification', methods=['POST'])
def predict_classification():
    file = request.files.get('image')
    if not file or file.filename == "":
        return "No file selected"

    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    # Save display copy
    img = cv2.imread(filepath)
    display_path = os.path.join(UPLOAD_FOLDER, "display.jpg")
    cv2.imwrite(display_path, img)

    # Run prediction using subprocess
    try:
        process = subprocess.run(
            [VENV_PYTHON, PREDICT_FILE, filepath, "classification"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True
        )
        result = process.stdout.strip() or "Prediction Failed"
    except FileNotFoundError as e:
        return f"FileNotFoundError: {e}"
    except subprocess.CalledProcessError as e:
        return f"Prediction Error:\n{e.stderr}"

    return render_template(
        "result.html",
        image="/static/uploads/display.jpg",
        prediction=result,
        mode="classification"
    )


# ===============================
# SATELLITE MODE
# ===============================

@app.route('/predict_satellite', methods=['POST'])
def predict_satellite():
    file = request.files.get('image')
    if not file or file.filename == "":
        return "No file selected"

    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    img = cv2.imread(filepath)
    display_path = os.path.join(UPLOAD_FOLDER, "display.jpg")
    cv2.imwrite(display_path, img)

    try:
        process = subprocess.run(
            [VENV_PYTHON, PREDICT_FILE, filepath, "satellite"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True
        )
    except FileNotFoundError as e:
        return f"FileNotFoundError: {e}"
    except subprocess.CalledProcessError as e:
        return f"Satellite Prediction Error:\n{e.stderr}"

    return render_template(
        "result.html",
        image="/static/uploads/display.jpg",
        prediction="Processed",
        mode="satellite"
    )


# ===============================
# SEGMENTATION MODE
# ===============================

@app.route('/segmentation', methods=['POST'])
def predict_segmentation():
    file = request.files.get('image')
    if not file or file.filename == "":
        return "No file selected"

    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    # Run UNet segmentation
    try:
        segment_image(filepath)  # ensure this function saves output to static/results/segmented_display.jpg
    except Exception as e:
        return f"Segmentation Error: {e}"

    segmented_path = "/static/results/segmented_display.jpg"  # ensure file exists
    return render_template(
        "satellite_result.html",
        image=segmented_path,
        prediction="Segmentation Completed",
        mode="segmentation"
    )


# ===============================
# OPEN QGIS
# ===============================

@app.route('/open_qgis', methods=['POST'])
def open_qgis():
    qgis_path = r"C:\Program Files\QGIS 3.40.15\bin\qgis-ltr.bat"
    tif_path = os.path.abspath("output/segmented_output.tif")

    if not os.path.exists(tif_path):
        return f"Error: Segmented output file not found at {tif_path}"

    try:
        subprocess.Popen(f'"{qgis_path}" "{tif_path}"', shell=True)
    except FileNotFoundError as e:
        return f"QGIS Not Found: {e}"

    return "Opened"


# ===============================
# RUN APP
# ===============================

if __name__ == "__main__":
    app.run(debug=True)