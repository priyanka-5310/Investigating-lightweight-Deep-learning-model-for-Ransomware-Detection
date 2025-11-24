import ast
import sys
import pandas as pd
import numpy as np
import joblib
from tensorflow.keras.models import load_model

# -------------------------
# Input parsing helpers
# -------------------------
def parse_input(user_text, feature_names):
    user_text = user_text.strip()

    # JSON / dict
    try:
        if user_text.startswith("{") and user_text.endswith("}"):
            d = ast.literal_eval(user_text)
            if isinstance(d, dict):
                return pd.DataFrame([d])
    except Exception:
        pass

    # key=value pairs
    if "=" in user_text:
        try:
            parts = [p.strip() for p in user_text.split(",") if p.strip()]
            d = {}
            for p in parts:
                if "=" not in p:
                    raise ValueError("Malformed key=value pair.")
                k, v = p.split("=", 1)
                k = k.strip()
                v = v.strip()
                try:
                    v_parsed = float(v) if ('.' in v or v.isdigit() or v.lstrip('-').replace('.', '', 1).isdigit()) else ast.literal_eval(v)
                except Exception:
                    v_parsed = v
                d[k] = v_parsed
            return pd.DataFrame([d])
        except Exception:
            pass

    # comma-separated positional values
    parts = [p.strip() for p in user_text.split(",") if p.strip()]
    d = {}
    for i, col in enumerate(feature_names):
        if i < len(parts):
            try:
                v = float(parts[i]) if ('.' in parts[i] or parts[i].isdigit() or parts[i].lstrip('-').replace('.', '', 1).isdigit()) else ast.literal_eval(parts[i])
            except Exception:
                v = parts[i]
        else:
            v = 0
        d[col] = v
    return pd.DataFrame([d])

def to_numeric_df(df):
    return df.apply(pd.to_numeric, errors='coerce').fillna(0)

# -------------------------
# Real-time prediction
# -------------------------
def main():
    print("Loading models and preprocessors... (few seconds)")

    try:
        cnn_model = load_model("artifacts/binary_cnn.h5")
        mlp_model = load_model("artifacts/binary_mlp.h5")
        attack_clf = joblib.load("artifacts/attack_type_model.joblib")
        attack_le = joblib.load("artifacts/attack_type_le.joblib")
        scaler = joblib.load("artifacts/scaler.pkl")
        feature_selector = joblib.load("artifacts/feature_selector.pkl")
    except Exception as e:
        print("Error loading models:", e)
        sys.exit(1)

    feature_names = list(feature_selector.feature_names_in_)
    print(f"✅ Models loaded. Expecting {len(feature_names)} features.")
    print("Feature order (first 10):", feature_names[:10], "..." if len(feature_names) > 10 else "")

    print("\nInteractive mode — paste one row and press Enter.")
    print("Type 'exit' or 'quit' to stop.\n")

    while True:
        try:
            user_text = input("Enter row > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

        if not user_text:
            continue
        if user_text.lower() in ("exit", "quit", "q"):
            print("Exiting.")
            break

        # parse input
        try:
            df_row = parse_input(user_text, feature_names)
        except Exception as e:
            print("❌ Could not parse input:", e)
            continue

        # numeric conversion
        df_row = to_numeric_df(df_row)

        # keep only model features & correct order
        df_row = df_row.reindex(columns=feature_names, fill_value=0)

        # preprocessing
        try:
            X_selected = feature_selector.transform(df_row)
            X_scaled = scaler.transform(X_selected)
        except Exception as e:
            print("❌ Preprocessing error:", e)
            continue

        X_cnn = np.expand_dims(X_scaled, axis=2)

        # predictions
        try:
            p_mlp = mlp_model.predict(X_scaled, verbose=0).ravel()[0]
            p_cnn = cnn_model.predict(X_cnn, verbose=0).ravel()[0]
            p_avg = (p_mlp + p_cnn) / 2.0
            threshold = 0.5
            binary_label = int(p_avg >= threshold)
            binary_text = "Malicious" if binary_label == 1 else "Benign"

            attack_label = "Benign"
            if binary_label == 1:
                try:
                    pred_idx = attack_clf.predict(X_scaled)[0]
                    if pred_idx >= len(attack_le.classes_):
                        attack_label = "Unknown"
                    else:
                        attack_label = attack_le.inverse_transform([pred_idx])[0]
                except Exception:
                    attack_label = "Unknown"

        except Exception as e:
            print("❌ Prediction error:", e)
            continue

        # display
        print("\n--- Prediction Result ---")
        print(f"Binary: {binary_text} ")
        print(f"Attack Type: {attack_label}")
        print("-------------------------\n")

if __name__ == "__main__":
    main()
