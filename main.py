import os
import joblib
import numpy as np
import librosa

from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier




# =========================================================
#  FEATURE EXTRACTION
# =========================================================

def extract_features(file_path, duration=30):
    """
    Extract MFCC, chroma, spectral features, ZCR, RMS, spectral contrast, and tempo.
    Returns a flat feature vector for a single audio file.
    """
    y, sr = librosa.load(file_path, duration=duration)

    def mean_var(f):
        return np.mean(f, axis=1), np.var(f, axis=1)

    # MFCC
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_mean, mfcc_var = mean_var(mfcc)

    # Chroma
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    chroma_mean, chroma_var = mean_var(chroma)

    # Spectral centroid
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    centroid_mean, centroid_var = mean_var(centroid)

    # Rolloff
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    rolloff_mean, rolloff_var = mean_var(rolloff)

    # Spectral bandwidth
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    bandwidth_mean, bandwidth_var = mean_var(bandwidth)

    # Zero crossing rate
    zcr = librosa.feature.zero_crossing_rate(y)
    zcr_mean, zcr_var = mean_var(zcr)

    # RMS energy
    rms = librosa.feature.rms(y=y)
    rms_mean, rms_var = mean_var(rms)

    # Spectral contrast
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    contrast_mean, contrast_var = mean_var(contrast)

    # Tempo
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)

    # Flatten to vector
    return np.hstack([
        mfcc_mean, mfcc_var,
        chroma_mean, chroma_var,
        centroid_mean, centroid_var,
        rolloff_mean, rolloff_var,
        bandwidth_mean, bandwidth_var,
        zcr_mean, zcr_var,
        rms_mean, rms_var,
        contrast_mean, contrast_var,
        tempo
    ])


# =========================================================
#  MACHINE LEARNING LOGIC (Training, loading, prediction)
# =========================================================

MODEL_PATH = "genre_classifier.joblib"
SCALER_PATH = "feature_scaler.joblib"


def load_or_train_model(dataset_path):
    """
    Loads an existing model if possible; otherwise trains a new model.
    Returns (model, scaler, training_metadata).
    """
    # Try loading existing model
    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        clf = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        print("Loaded trained model and scaler from file.")
        return clf, scaler, None

    print("No model found — training a new one...")

    # Load dataset
    genres = [g for g in os.listdir(dataset_path)
              if os.path.isdir(os.path.join(dataset_path, g))]

    X, y = [], []

    for genre in genres:
        genre_folder = os.path.join(dataset_path, genre)
        for fname in os.listdir(genre_folder):
            if not fname.lower().endswith((".mp3", ".wav")):
                continue
            path = os.path.join(genre_folder, fname)
            try:
                X.append(extract_features(path))
                y.append(genre)
            except Exception as e:
                print(f"Feature extraction failed for {path}: {e}")

    X = np.array(X)
    y = np.array(y)

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    # Hyperparameter tuning for Random Forest
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [10, 20, None],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2],
    }

    rf = RandomForestClassifier(random_state=42)
    grid = GridSearchCV(rf, param_grid, cv=5, n_jobs=-1)
    grid.fit(X_train, y_train)

    best_rf = grid.best_estimator_
    print("Best RF params:", grid.best_params_)

    # Ensemble classifier
    clf = VotingClassifier(
        estimators=[
            ("rf", best_rf),
            ("svm", SVC(probability=True, random_state=42)),
            ("gb", GradientBoostingClassifier(random_state=42)),
        ],
        voting="soft"
    )

    clf.fit(X_train, y_train)

    # Save model
    joblib.dump(clf, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print("Trained new model and saved to disk.")

    # Evaluation
    cv_scores = cross_val_score(clf, X_scaled, y, cv=5)
    y_pred = clf.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_pred)

    return clf, scaler, {
        "X_test": X_test,
        "y_test": y_test,
        "y_pred": y_pred,
        "cv_scores": cv_scores,
        "test_accuracy": test_accuracy
    }


def classify_song(file_path, model, scaler):
    features = extract_features(file_path).reshape(1, -1)
    scaled = scaler.transform(features)
    return model.predict(scaled)[0]

# =========================================================
#  MAIN SCRIPT
# =========================================================

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(base_dir, "Data", "genres_original")

    model, scaler, meta = load_or_train_model(dataset_path)