# train_and_realtime.py
"""
Hybrid CNN + MLP training and real-time prediction for balanced.csv

Usage:
    python train_and_realtime.py

Outputs:
    artifacts/
      - scaler.pkl
      - feature_selector.pkl
      - encoders.pkl        (dict of LabelEncoders for categorical features)
      - binary_cnn.h5
      - binary_mlp.h5
      - attack_type_model.joblib
      - preprocessing_info.json
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Conv1D, GlobalMaxPooling1D, Input, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# -------------------------
# Config / Hyperparams
# -------------------------
CSV_PATH = 'balanced.csv'   # path to your uploaded CSV
ARTIFACT_DIR = 'artifacts'
RANDOM_STATE = 42
TEST_SIZE = 0.2
VAL_SIZE = 0.1
K_BEST = 30
SMOTE_SAMPLING = True
CNN_EPOCHS = 30
MLP_EPOCHS = 30
BATCH_SIZE = 32

os.makedirs(ARTIFACT_DIR, exist_ok=True)

# -------------------------
# 1) Load CSV + normalize column names
# -------------------------
df = pd.read_csv(CSV_PATH)
print("Loaded CSV shape:", df.shape)

# Normalize column names (lowercase + strip spaces)
df.columns = df.columns.str.strip().str.lower()

# Debug print
print("Columns in CSV:", list(df.columns))

# Check required columns (case-insensitive)
# Normalize column names
df.columns = df.columns.str.strip().str.lower()

# Rename to match your script
df.rename(columns={'attack type': 'attack_type'}, inplace=True)

if 'label' not in df.columns or 'attack_type' not in df.columns:
    print("Columns found:", list(df.columns))
    raise ValueError("CSV must contain 'label' and 'attack_type' columns (case-insensitive).")

# -------------------------
# 2) Drop unnecessary columns
# -------------------------
drop_like = [c for c in df.columns if c in ('id', 'timestamp', 'time', 'date', 'flow_id')]
df = df.drop(columns=[c for c in drop_like if c in df.columns], errors='ignore')
print("After dropping ID/time-like columns:", df.shape)

# -------------------------
# 3) Separate targets and features
# -------------------------
y_bin = df['label'].astype(int)
y_attack = df['attack_type'].astype(str)
X = df.drop(columns=['label', 'attack_type'])
print("Feature matrix shape:", X.shape)

# -------------------------
# 4) Encode categorical features
# -------------------------
encoders = {}
X_encoded = X.copy()
for col in X.columns:
    if X[col].dtype == 'object' or X[col].dtype.name == 'category':
        le = LabelEncoder()
        X_encoded[col] = le.fit_transform(X[col].astype(str))
        encoders[col] = le

joblib.dump(encoders, os.path.join(ARTIFACT_DIR, 'encoders.pkl'))
print("Encoders saved for categorical features:", list(encoders.keys()))

# -------------------------
# 5) Fill missing numeric values
# -------------------------
for col in X_encoded.columns:
    if pd.api.types.is_numeric_dtype(X_encoded[col]):
        median_val = X_encoded[col].median()
        X_encoded[col].fillna(median_val, inplace=True)

# -------------------------
# 6) Feature selection
# -------------------------
k = min(K_BEST, X_encoded.shape[1])
selector = SelectKBest(score_func=mutual_info_classif, k=k)
selector.fit(X_encoded.fillna(0), y_bin)
X_selected = selector.transform(X_encoded.fillna(0))
selected_features = [X_encoded.columns[i] for i in selector.get_support(indices=True)]
print(f"Selected top {k} features:", selected_features)

joblib.dump(selector, os.path.join(ARTIFACT_DIR, 'feature_selector.pkl'))

# -------------------------
# 7) Scaling
# -------------------------
scaler = RobustScaler()
X_scaled = scaler.fit_transform(X_selected)
joblib.dump(scaler, os.path.join(ARTIFACT_DIR, 'scaler.pkl'))

prep_info = {'selected_features': selected_features, 'k_best': k, 'categorical_encoders': list(encoders.keys())}
with open(os.path.join(ARTIFACT_DIR, 'preprocessing_info.json'), 'w') as f:
    json.dump(prep_info, f, indent=2)

# -------------------------
# 8) Split data
# -------------------------
X_train_full, X_test, y_train_full, y_test, attack_train_full, attack_test = train_test_split(
    X_scaled, y_bin.values, y_attack.values, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_bin)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=VAL_SIZE, random_state=RANDOM_STATE, stratify=y_train_full)

print("Train/Val/Test shapes:", X_train.shape, X_val.shape, X_test.shape)

# -------------------------
# 9) SMOTE for balancing
# -------------------------
if SMOTE_SAMPLING:
    sm = SMOTE(random_state=RANDOM_STATE)
    X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
    print("After SMOTE:", X_train_res.shape, y_train_res.shape)
else:
    X_train_res, y_train_res = X_train, y_train

# -------------------------
# 10) Define models
# -------------------------
n_features = X_scaled.shape[1]

def build_mlp(input_dim):
    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(0.25),
        Dense(64, activation='relu'),
        BatchNormalization(),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer=Adam(learning_rate=1e-3), loss='binary_crossentropy', metrics=['accuracy'])
    return model

def build_cnn(input_dim):
    model = Sequential([
        Input(shape=(input_dim, 1)),
        Conv1D(filters=32, kernel_size=3, activation='relu'),
        BatchNormalization(),
        Conv1D(filters=64, kernel_size=3, activation='relu'),
        GlobalMaxPooling1D(),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer=Adam(learning_rate=1e-3), loss='binary_crossentropy', metrics=['accuracy'])
    return model

mlp = build_mlp(n_features)
cnn = build_cnn(n_features)

# -------------------------
# 11) Training callbacks
# -------------------------
callbacks = [
    EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1)
]

# -------------------------
# 12) Train MLP
# -------------------------
print("Training MLP...")
history_mlp = mlp.fit(X_train_res, y_train_res,
    validation_data=(X_val, y_val),
    epochs=MLP_EPOCHS, batch_size=BATCH_SIZE, callbacks=callbacks, verbose=2)

mlp.save(os.path.join(ARTIFACT_DIR, 'binary_mlp.h5'))
print("MLP saved.")
 
# -------------------------
# 13) Train CNN
# -------------------------
X_train_res_cnn = X_train_res.reshape((-1, n_features, 1))
X_val_cnn = X_val.reshape((-1, n_features, 1))
X_test_cnn = X_test.reshape((-1, n_features, 1))

print("Training CNN...")
history_cnn = cnn.fit(X_train_res_cnn, y_train_res,
    validation_data=(X_val_cnn, y_val),
    epochs=CNN_EPOCHS, batch_size=BATCH_SIZE, callbacks=callbacks, verbose=2)

cnn.save(os.path.join(ARTIFACT_DIR, 'binary_cnn.h5'))
print("CNN saved.")

# -------------------------
# 14) Evaluate ensemble
# -------------------------
print("Evaluating hybrid model...")
probs_mlp = mlp.predict(X_test).ravel()
probs_cnn = cnn.predict(X_test_cnn).ravel()
probs_avg = (probs_mlp + probs_cnn) / 2.0
y_pred = (probs_avg >= 0.5).astype(int)

print("Classification report (Hybrid CNN+MLP):")
print(classification_report(y_test, y_pred))
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
print("Accuracy:", accuracy_score(y_test, y_pred))

# -------------------------
# 15) Train Attack_type classifier
# -------------------------
print("Training Attack_type classifier...")
malicious_mask = (y_bin == 1)
X_mal = X_scaled[malicious_mask]
attack_mal = y_attack[malicious_mask]

attack_le = LabelEncoder()
attack_y_enc = attack_le.fit_transform(attack_mal)

if len(np.unique(attack_y_enc)) >= 2:
    X_train_a, X_test_a, y_train_a, y_test_a = train_test_split(
        X_mal, attack_y_enc, test_size=0.2, random_state=RANDOM_STATE, stratify=attack_y_enc)
    attack_clf = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)
    attack_clf.fit(X_train_a, y_train_a)
    preds_a = attack_clf.predict(X_test_a)
    print("Attack_type classifier report:")
    print(classification_report(y_test_a, preds_a, target_names=attack_le.classes_))
    joblib.dump(attack_clf, os.path.join(ARTIFACT_DIR, 'attack_type_model.joblib'))
    joblib.dump(attack_le, os.path.join(ARTIFACT_DIR, 'attack_type_le.joblib'))
    print("Attack_type model saved.")
else:
    print("Skipping Attack_type classifier training (not enough samples).")

# -------------------------
# 16) Real-time prediction helper
# -------------------------
def preprocess_single(sample_dict):
    encs = joblib.load(os.path.join(ARTIFACT_DIR, 'encoders.pkl'))
    sel = joblib.load(os.path.join(ARTIFACT_DIR, 'feature_selector.pkl'))
    sc = joblib.load(os.path.join(ARTIFACT_DIR, 'scaler.pkl'))
    with open(os.path.join(ARTIFACT_DIR, 'preprocessing_info.json')) as f:
        info = json.load(f)
    sel_feats = info['selected_features']

    row = {feat: sample_dict.get(feat, 0) for feat in sel_feats}
    df_row = pd.DataFrame([row])

    for col, le in encs.items():
        if col in df_row.columns:
            try:
                df_row[col] = le.transform(df_row[col].astype(str))
            except Exception:
                df_row[col] = [0]

    arr = sel.transform(df_row.fillna(0))
    arr_scaled = sc.transform(arr)
    return arr_scaled

def predict_single(sample_dict):
    x = preprocess_single(sample_dict)
    x_cnn = x.reshape((1, x.shape[1], 1))
    mlp_model = tf.keras.models.load_model(os.path.join(ARTIFACT_DIR, 'binary_mlp.h5'))
    cnn_model = tf.keras.models.load_model(os.path.join(ARTIFACT_DIR, 'binary_cnn.h5'))
    p_mlp = mlp_model.predict(x).ravel()[0]
    p_cnn = cnn_model.predict(x_cnn).ravel()[0]
    p_avg = (p_mlp + p_cnn) / 2.0
    label_pred = int(p_avg >= 0.5)

    result = {'label_pred': label_pred, 'label_prob': float(p_avg)}
    if label_pred == 0:
        result['final'] = 'Benign'
    else:
        if os.path.exists(os.path.join(ARTIFACT_DIR, 'attack_type_model.joblib')):
            clf = joblib.load(os.path.join(ARTIFACT_DIR, 'attack_type_model.joblib'))
            le = joblib.load(os.path.join(ARTIFACT_DIR, 'attack_type_le.joblib'))
            pred_idx = clf.predict(x)[0]
            result['final'] = f"Attack type: {le.inverse_transform([pred_idx])[0]}"
        else:
            result['final'] = 'Malicious (attack type model not available)'
    return result

# -------------------------
# 17) Demo prediction
# -------------------------
print("\n--- Demo single-sample prediction using first row ---")
try:
    sample = {feat: X.iloc[0][feat] for feat in selected_features if feat in X.columns}
    print("Demo prediction:", predict_single(sample))
except Exception as e:
    print("Demo prediction failed:", e)

print("\nAll artifacts saved in:", ARTIFACT_DIR)
