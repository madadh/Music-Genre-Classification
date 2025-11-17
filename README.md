# 🎵 Music Genre Classification Using Machine Learning & Audio Feature Extraction

This project is a **music genre classification system** developed as part of a university module on **Machine Learning** and **Fourier Transform–based signal processing**.
It uses a combination of **audio feature extraction**, **statistical learning models**, and an **ensemble classifier** to recognize the genre of a song from its raw audio waveform.

The project is written in **Python**, using **Librosa** for signal processing and **scikit-learn** for machine learning.

---

## 🚀 Features

* 🎧 **Automatic feature extraction** from raw audio:

  * MFCCs, chroma, spectral centroid, rolloff, bandwidth
  * Zero-crossing rate, RMS energy
  * Spectral contrast
  * Tempo estimation
* 🤖 **Machine learning models**:

  * Random Forest
  * Support Vector Machine (SVM)
  * Gradient Boosting
  * **Soft-voting Ensemble** classifier (final model)
* 📊 **Cross-validation and performance evaluation**
* 🔍 **Genre prediction** for new audio files

---

## 📚 Project Context

This repository was created as part of a **group coursework project** focused on:

* Understanding the relationship between **time-series audio signals** and their **Fourier-domain representations**
* Applying **machine learning techniques** to real-world data
* Evaluating model performance and tuning hyperparameters
* Visualizing results using statistical plots

---

## 🧠 Model Architecture

The system follows a pipeline structure:

### 1️⃣ Feature Extraction

Raw audio is converted into meaningful numerical descriptors using Librosa. This includes both **spectral** and **temporal** features.

### 2️⃣ Preprocessing

Features are normalized using a StandardScaler.

### 3️⃣ Model Training

Three classifiers are trained:

* **RandomForestClassifier**
* **SVC (RBF kernel)**
* **GradientBoostingClassifier**

These models are then combined in a **VotingClassifier** with soft voting, which consistently produced the highest accuracy.

### 4️⃣ Evaluation

The model is evaluated using:

* Test-set accuracy
* 5-fold cross-validation
* Confusion matrices
* Ensemble vs. individual model comparison

---

## 📸 Visual Results

### **Confusion Matrix**


```md
![Confusion Matrix](grid.png)
```

---

### **Model Accuracy Comparison**


```md
![Model Comparison](model_comparison.png)
```

---


## 🧪 Results Summary

* The **ensemble model** consistently outperforms the individual models.
* High confidence in genres with regular and consistent instruementation such as classical and metal
* Misclassifications occur mainly in genres with diverse and broad instrumentation such as rock and pop

---

## 🛠️ Technologies Used

* **Python 3.10+**
* **Librosa**
* **NumPy / SciPy**
* **scikit-learn**
* **Matplotlib / Seaborn**
* **Joblib**

---
