"""
Train a file-based malware classifier using the 12 file-level features.
This creates a model compatible with the file upload feature extractor.
"""
import os
import json
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.model_selection import train_test_split
import joblib
from app import build_features_from_file, order_features_dict

ARTIFACTS_FOLDER = "artifacts"
UPLOAD_FOLDER = "uploads"

# Define the 12 file-level features we extract
FILE_FEATURES = [
    "file_size",
    "entropy",
    "num_printable_strings",
    "avg_string_length",
    "byte_unique_count",
    "byte_mode",
    "byte_mean",
    "num_lines",
    "num_slashes",
    "ext_is_exe",
    "ext_is_pdf",
    "ext_is_docx"
]

def extract_file_features(file_path):
    """Extract the 12 file-level features from a file."""
    if not os.path.exists(file_path):
        return None
    
    with open(file_path, "rb") as f:
        file_bytes = f.read()
    
    filename = os.path.basename(file_path)
    features_dict = build_features_from_file(file_path, filename, file_bytes)
    
    # Order features as defined
    X = np.array([float(features_dict.get(f, 0.0)) for f in FILE_FEATURES])
    return X

def create_training_dataset():
    """Create training dataset from available files + synthetic labels."""
    X_list = []
    y_list = []
    
    # Map files to labels (benign=0, malicious=1)
    file_labels = {
        "pdf_clean.pdf": 0,  # benign
        "pdf_js.pdf": 1,  # malicious (has JavaScript)
        "pdf_launch.pdf": 1,  # malicious (has /Launch)
        "malicious_valid.pdf": 1,  # malicious (synthetic with JS)
        "gear_detection_paper_final_1.pdf": 0,  # benign (research paper)
        "research_paper-1.docx.pdf": 0,  # benign (research paper)
    }
    
    print("Extracting features from files:")
    for filename, label in file_labels.items():
        file_path = os.path.join(UPLOAD_FOLDER, filename)
        if os.path.exists(file_path):
            try:
                features = extract_file_features(file_path)
                if features is not None:
                    X_list.append(features)
                    y_list.append(label)
                    label_name = "benign" if label == 0 else "malicious"
                    print(f"  ✓ {filename:40} -> {label_name:12} (size={os.path.getsize(file_path):,})")
            except Exception as e:
                print(f"  ✗ {filename:40} -> ERROR: {e}")
        else:
            print(f"  - {filename:40} -> NOT FOUND")
    
    if not X_list:
        raise ValueError("No training files found!")
    
    X = np.array(X_list)
    y = np.array(y_list)
    print(f"\nTotal training samples: {len(X)} (benign={sum(y==0)}, malicious={sum(y==1)})")
    return X, y

def train_model():
    """Train RandomForest classifier on file features."""
    print("\n=== Training File-Based Malware Classifier ===\n")
    
    # Create training data
    X, y = create_training_dataset()
    
    # Scale features
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Encode labels
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    
    print(f"\nLabel encoding: {dict(zip(encoder.classes_, encoder.transform(encoder.classes_)))}")
    print(f"Classes: {list(encoder.classes_)}")
    
    # Train model
    print("\nTraining RandomForestClassifier...")
    model = RandomForestClassifier(n_estimators=50, random_state=42, max_depth=10, n_jobs=-1)
    model.fit(X_scaled, y_encoded)
    
    print(f"Model trained. Feature importance:")
    for feat, imp in zip(FILE_FEATURES, model.feature_importances_):
        print(f"  {feat:25} : {imp:.4f}")
    
    # Save artifacts
    print(f"\nSaving artifacts to {ARTIFACTS_FOLDER}/:")
    
    model_path = os.path.join(ARTIFACTS_FOLDER, "attack_type_model.joblib")
    joblib.dump(model, model_path)
    print(f"  ✓ Model: {model_path}")
    
    scaler_path = os.path.join(ARTIFACTS_FOLDER, "scaler.pkl")
    joblib.dump(scaler, scaler_path)
    print(f"  ✓ Scaler: {scaler_path}")
    
    encoder_path = os.path.join(ARTIFACTS_FOLDER, "attack_type_le.joblib")
    joblib.dump(encoder, encoder_path)
    print(f"  ✓ Encoder: {encoder_path}")
    
    # Create preprocessing_info.json
    preproc_info = {
        "feature_order": FILE_FEATURES,
        "selected_features": FILE_FEATURES,
        "k_best": len(FILE_FEATURES),
        "categorical_encoders": [],
        "label_encoder_classes": [str(c) for c in encoder.classes_],  # Convert numpy types to Python strings
        "scaler_type": "RobustScaler"
    }
    
    preproc_path = os.path.join(ARTIFACTS_FOLDER, "preprocessing_info.json")
    with open(preproc_path, "w") as f:
        json.dump(preproc_info, f, indent=2)
    print(f"  ✓ Preprocessing info: {preproc_path}")
    
    print("\n✅ Training complete! Model is ready for file-based malware detection.\n")
    
    return model, scaler, encoder

if __name__ == "__main__":
    train_model()
