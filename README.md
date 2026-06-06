# 🧠 Brain Tumor Detection using Deep Learning (VGG16 Transfer Learning)

![Python](https://img.shields.io/badge/Python-3.10-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)
![Deep Learning](https://img.shields.io/badge/DeepLearning-VGG16-red)
![Flask](https://img.shields.io/badge/Flask-WebApp-green)
![Status](https://img.shields.io/badge/Project-Completed-brightgreen)

---

## 🚀 Project Overview

This project is a **Brain Tumor Classification system** built using **Deep Learning (VGG16 Transfer Learning)**. It classifies MRI brain scans into multiple categories and provides predictions through a **Flask-based web application**.

The system helps in:
- Detecting presence of brain tumor
- Classifying tumor type
- Providing real-time predictions via web UI

---

## 🧬 Dataset Classes

The dataset contains four categories:

- **Glioma** → Tumor from glial cells (aggressive, irregular shape)
- **Meningioma** → Tumor in brain membranes (well-defined structure)
- **Pituitary** → Tumor in pituitary gland region
- **No Tumor** → Healthy MRI scans

---

## 📁 Dataset Structure

```
Dataset/
│
├── Training/
│   ├── glioma/
│   ├── meningioma/
│   ├── pituitary/
│   └── notumor/
│
├── Testing/
│   ├── glioma/
│   ├── meningioma/
│   ├── pituitary/
│   └── notumor/

```

---

## 🧠 Transfer Learning (VGG16)

This project uses **VGG16 pretrained on ImageNet**.

### Why VGG16?
- Strong feature extraction ability
- Works well on medical image datasets
- Reduces training time significantly

### Model Architecture:
- VGG16 (without top layers)
- Frozen convolutional base
- Custom classification head:
  - Flatten layer
  - Dense layers
  - Dropout for regularization
  - Softmax output (4 classes)

---

## ⚙️ Installation

### 1️⃣ Clone Repository
```bash
git clone https://github.com/ToobaRani01/Tumor-Detection.git
cd Tumor-Detection
```

---

### 2️⃣ Create Virtual Environment

**Windows**

```bash
python -m venv venv
venv\Scripts\activate
```

**Mac/Linux**

```bash
python3 -m venv venv
source venv/bin/activate
```

---

### 3️⃣ Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## ▶️ Run Flask Application

Make sure model file exists:

```
brain_tumor_model.h5
```

Run app:

```bash
python main.py
```

Open in browser:

```
http://127.0.0.1:5000
```

Upload MRI image and get prediction instantly.

---

## 📓 Jupyter Notebook (Training)

Open:

```
TumorDetection.ipynb
```

Includes:

- Data preprocessing
- Image augmentation
- VGG16 model training
- Evaluation
- Model saving as `.h5`

---

## 🔬 Techniques Used

### 📌 Data Augmentation

Using `ImageDataGenerator`:

- Rotation
- Zoom
- Flip
- Brightness adjustment

Improves generalization and reduces overfitting.

---

### 📌 Transfer Learning

- Pretrained VGG16 used as feature extractor
- Custom classifier added
- Fine-tuning applied for better accuracy

---

## 📂 Project Structure

```
Tumor-Detection/
│
├── main.py                  # Flask web app
├── brain_tumor_model.h5    # Trained model
├── TumorDetection.ipynb    # Training notebook
│
├── Dataset/
├── templates/
│   └── index.html
│
├── uploads/
└── requirements.txt
```

---

## 🧪 Training Pipeline

1. Load dataset from folders
2. Preprocess images
3. Apply augmentation
4. Load **VGG16 model**
5. Freeze base layers
6. Add classification head
7. Train model using Adam optimizer
8. Save trained model (`.h5`)

---

## 📊 Evaluation Metrics

- Accuracy
- Loss curves
- Confusion Matrix
- Precision / Recall / F1-score

---

## 🎨 Web App UI

- Simple upload interface
- Clean medical-themed design
- Real-time prediction display
- Built using Flask + HTML/CSS

---

## 💡 Future Improvements

- Replace VGG16 with EfficientNet / ResNet50
- Add Grad-CAM explainability (heatmaps)
- Deploy on cloud (Render / HuggingFace Spaces)
- Add user authentication system
- Improve dataset balancing

---

## 👩‍💻 Author

**Tooba Rani**
GitHub: [ToobaRani01](https://github.com/ToobaRani01)

---

## 📌 Notes

- Training requires GPU for better performance
- Ensure preprocessing is same for training and inference
- Model file must be placed in root directory before running app

---

⭐ If you like this project, don’t forget to star the repository!

---