# 🛰️ Predicting Urban Land Cover Using Classification

A deep learning-based image classification project that identifies different urban land cover types from satellite imagery using Convolutional Neural Networks (CNN). The project utilizes the EuroSAT RGB dataset to classify land cover categories, supporting applications such as urban planning, environmental monitoring, and land resource management.

---

## 📌 Project Overview

Urban land cover classification plays a vital role in remote sensing and geospatial analysis. This project leverages a Convolutional Neural Network (CNN) to automatically classify satellite images into different land cover categories based on the EuroSAT RGB dataset.

The model learns spatial patterns from satellite imagery and predicts the corresponding land cover class with high accuracy.

---

## 🚀 Features

- Satellite image classification using Deep Learning
- Image preprocessing and normalization
- CNN-based classification model
- Model training and validation
- Performance evaluation using accuracy and loss metrics
- Prediction on unseen satellite images
- Visualization of training history and results

---

## 🛠️ Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Matplotlib
- Google Colab
- Jupyter Notebook

---

## 📂 Dataset

**Dataset:** EuroSAT RGB Dataset

The EuroSAT dataset consists of Sentinel-2 satellite images covering multiple land use and land cover classes.

Example classes include:

- Annual Crop
- Forest
- Herbaceous Vegetation
- Highway
- Industrial
- Pasture
- Permanent Crop
- Residential
- River
- Sea/Lake

Dataset Source:
https://github.com/phelber/EuroSAT

---

## ⚙️ Project Workflow

1. Load the EuroSAT RGB dataset
2. Perform image preprocessing
   - Resize images
   - Normalize pixel values
   - Assign labels
3. Split the dataset into training and testing sets
4. Build a CNN model
5. Train the model
6. Evaluate model performance
7. Predict land cover classes for new satellite images
8. Visualize training accuracy and loss

---

## 🧠 Model Architecture

The CNN model consists of:

- Convolutional Layers
- Max Pooling Layers
- Dropout Layers
- Fully Connected Dense Layers
- Softmax Output Layer

The architecture is designed to effectively learn spatial features from satellite imagery.

---

## 📊 Results

The model was evaluated using:

- Training Accuracy
- Validation Accuracy
- Loss Curves
- Classification Predictions

The trained model successfully classifies different land cover categories from satellite images with good performance.

---

## 🌍 Applications

- Urban Planning
- Land Cover Mapping
- Environmental Monitoring
- Smart City Development
- Agricultural Analysis
- Disaster Management
- Remote Sensing
- Geospatial Intelligence

---

## 📁 Project Structure

```
Predicting-Urban-Land-Cover-Using-Classification/
│
├── Dataset/
├── notebooks/
├── models/
├── images/
├── results/
├── app.py (if applicable)
├── requirements.txt
├── README.md
└── LICENSE
```

---

## ▶️ Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/Predicting-Urban-Land-Cover-Using-Classification.git
```

Move into the project directory:

```bash
cd Predicting-Urban-Land-Cover-Using-Classification
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the notebook or Python script.

---

## 📈 Future Improvements

- Improve model accuracy using transfer learning
- Deploy as a web application using Flask or Streamlit
- Support additional satellite datasets
- Real-time satellite image prediction
- Interactive visualization dashboard

---

## 🤝 Contributing

Contributions are welcome!

Feel free to fork the repository, raise issues, or submit pull requests to improve the project.

---

## 📜 License

This project is intended for educational and research purposes.

---

## 👨‍💻 Author

**Charan**

Aspiring AI & Machine Learning Engineer passionate about Computer Vision, Remote Sensing, and Intelligent Systems.

GitHub: https://github.com/charan20406
LinkedIn: [https://linkedin.com/in/yourprofile](https://www.linkedin.com/in/uppara-sai-charan-6baa25354/)
