# app.py
import os
import io
import json
import math
import string
import joblib
import tempfile
from collections import Counter
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
import numpy as np
from malware_detector import detect_malware

# Patch sklearn compatibility - add missing attributes to loaded trees
def _patch_tree_compatibility():
    """Monkey-patch sklearn to handle models pickled with older versions."""
    try:
        from sklearn.tree._tree import Tree
        # Note: Tree is immutable, so we skip patching and instead handle
        # compatibility issues during model usage in _fix_sklearn_compatibility()
    except Exception as e:
        pass  # Non-critical, will be handled at runtime

_patch_tree_compatibility()

# Optional libraries
try:
    import pefile
except:
    pefile = None

try:
    import docx
except:
    docx = None

try:
    from pdfminer.high_level import extract_text as pdf_extract_text
except:
    pdf_extract_text = None

# ----------------- Config -----------------
UPLOAD_FOLDER = "uploads"
ARTIFACTS_FOLDER = "artifacts"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(ARTIFACTS_FOLDER, exist_ok=True)

app = Flask(__name__, template_folder="templates")
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200MB

# ----------------- Load artifacts -----------------
MODEL_PATH = os.path.join(ARTIFACTS_FOLDER, "model.pkl")
SCALER_PATH = os.path.join(ARTIFACTS_FOLDER, "scaler.pkl")
ENCODER_PATH = os.path.join(ARTIFACTS_FOLDER, "encoder.pkl")
PREPROC_PATH = os.path.join(ARTIFACTS_FOLDER, "preprocessing_info.json")

def _try_load(candidates):
    """Try loading from a list of candidate paths."""
    for p in candidates:
        if os.path.exists(p):
            try:
                print(f"✓ Loading: {p}")
                obj = joblib.load(p)
                # Fix scikit-learn version compatibility issues
                _fix_sklearn_compatibility(obj)
                return obj
            except Exception as e:
                print(f"✗ Failed to load {p}: {e}")
    return None

def _fix_sklearn_compatibility(obj):
    """Fix scikit-learn compatibility issues when loading models from older versions."""
    if hasattr(obj, 'tree_'):
        # Handle DecisionTreeClassifier - set missing attributes
        tree = obj.tree_
        if not hasattr(tree, 'monotonic_cst'):
            tree.monotonic_cst = None
        if not hasattr(tree, 'max_depth'):
            tree.max_depth = 0
    
    if hasattr(obj, 'estimators_'):
        # Handle RandomForestClassifier - fix each tree
        try:
            for tree_obj in obj.estimators_:
                if hasattr(tree_obj, 'tree_'):
                    tree = tree_obj.tree_
                    if not hasattr(tree, 'monotonic_cst'):
                        tree.monotonic_cst = None
                    if not hasattr(tree, 'max_depth'):
                        tree.max_depth = 0
        except:
            pass

# Load model, scaler, encoder with fallback to actual artifact names
model = _try_load([
    MODEL_PATH,
    os.path.join(ARTIFACTS_FOLDER, "attack_type_model.joblib")
])
scaler = _try_load([
    SCALER_PATH
])
encoder = _try_load([
    ENCODER_PATH,
    os.path.join(ARTIFACTS_FOLDER, "attack_type_le.joblib"),
    os.path.join(ARTIFACTS_FOLDER, "encoders.pkl")
])
FEATURE_ORDER = None

if os.path.exists(PREPROC_PATH):
    try:
        with open(PREPROC_PATH, "r", encoding="utf-8") as f:
            preproc = json.load(f)
        FEATURE_ORDER = preproc.get("feature_order", None)
        if FEATURE_ORDER:
            print(f"✓ Loaded feature order from preprocessing_info.json ({len(FEATURE_ORDER)} features)")
        else:
            print("Warning: feature_order not found in preprocessing_info.json")
    except Exception as e:
        print("Error loading preprocessing_info.json:", e)

if FEATURE_ORDER is None:
    # Fallback - 12 file-level features for file-based malware detection
    FEATURE_ORDER = ["file_size","entropy","num_printable_strings","avg_string_length",
                     "byte_unique_count","byte_mode","byte_mean","num_lines",
                     "num_slashes","ext_is_exe","ext_is_pdf","ext_is_docx"]
    print("Using fallback FEATURE_ORDER (12 file-level features)")

# ----------------- Feature extraction -----------------
def file_entropy(byte_arr: bytes) -> float:
    if not byte_arr: return 0.0
    counts = Counter(byte_arr)
    probs = [c / len(byte_arr) for c in counts.values()]
    return float(-sum(p * math.log2(p) for p in probs if p > 0))

def byte_statistics(byte_arr: bytes):
    if not byte_arr: return {"byte_unique_count":0,"byte_mode":0,"byte_mean":0}
    arr = np.frombuffer(byte_arr,dtype=np.uint8)
    unique = int(np.unique(arr).size)
    mode = int(Counter(arr).most_common(1)[0][0])
    mean = float(arr.mean())
    return {"byte_unique_count": unique, "byte_mode": mode, "byte_mean": mean}

def extract_printable_strings(byte_arr: bytes, min_len=4):
    printable = set(bytes(string.printable,"utf-8"))
    strings=[]
    current=bytearray()
    for b in byte_arr:
        if b in printable:
            current.append(b)
        else:
            if len(current)>=min_len:
                try: strings.append(current.decode("utf-8","ignore"))
                except: strings.append("")
            current=bytearray()
    if len(current)>=min_len:
        try: strings.append(current.decode("utf-8","ignore"))
        except: strings.append("")
    return strings

def safe_extract_text_from_docx(path):
    if docx is None: return ""
    try:
        doc = docx.Document(path)
        return "\n".join([p.text for p in doc.paragraphs])
    except:
        return ""

def safe_extract_text_from_pdf(path):
    if pdf_extract_text is None: return ""
    try: return pdf_extract_text(path)
    except: return ""

def pe_basic_info(byte_arr: bytes):
    if pefile is None: return {}
    try:
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp.write(byte_arr)
            tmp.flush()
            pe = pefile.PE(tmp.name)
            return {"pe_sections": len(pe.sections), "pe_is_exe": 1}
    except:
        return {"pe_sections":0,"pe_is_exe":0}

def build_features_from_file(path, filename, file_bytes):
    ext = os.path.splitext(filename)[1].lower().lstrip(".")
    size = len(file_bytes)
    ent = file_entropy(file_bytes)
    byte_stats = byte_statistics(file_bytes)
    strings = extract_printable_strings(file_bytes)
    num_strings = len(strings)
    avg_string_len = float(np.mean([len(s) for s in strings])) if strings else 0.0
    num_lines = file_bytes.count(b"\n")
    num_slashes = filename.count("/") + filename.count("\\")
    pe_info = pe_basic_info(file_bytes) if ext in ["exe","dll"] else {"pe_sections":0,"pe_is_exe":0}

    extracted_text=""
    try:
        if ext=="docx" and docx: extracted_text = safe_extract_text_from_docx(path)
        elif ext=="pdf" and pdf_extract_text: extracted_text = safe_extract_text_from_pdf(path)
    except: extracted_text=""

    num_tokens = len(extracted_text.split()) if extracted_text else 0
    avg_token_len = float(np.mean([len(t) for t in extracted_text.split()])) if num_tokens else 0.0

    features={
        "file_size":size,
        "entropy":ent,
        "num_printable_strings":num_strings,
        "avg_string_length":avg_string_len,
        "byte_unique_count":byte_stats["byte_unique_count"],
        "byte_mode":byte_stats["byte_mode"],
        "byte_mean":byte_stats["byte_mean"],
        "num_lines":int(num_lines),
        "num_slashes":num_slashes,
        "ext_is_exe":1 if ext in ["exe","dll"] else 0,
        "ext_is_pdf":1 if ext=="pdf" else 0,
        "ext_is_docx":1 if ext in ["docx","doc"] else 0,
        "pe_sections":pe_info.get("pe_sections",0),
        "pe_is_exe":pe_info.get("pe_is_exe",0),
        "num_tokens_text":num_tokens,
        "avg_token_len":avg_token_len
    }
    return features

def order_features_dict(features_dict, feature_order):
    return np.array([float(features_dict.get(f,0.0)) for f in feature_order]).reshape(1,-1)

# ----------------- Routes -----------------
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"ok":False,"error":"No file part"}),400
    f = request.files["file"]
    if f.filename=="":
        return jsonify({"ok":False,"error":"No file selected"}),400

    filename = secure_filename(f.filename)
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    f.save(save_path)

    with open(save_path,"rb") as fh:
        file_bytes = fh.read()

    features_dict = build_features_from_file(save_path, filename, file_bytes)
    X = order_features_dict(features_dict, FEATURE_ORDER)

    # Validate feature count against model expectation to avoid confusing sklearn errors
    expected = None
    if model is not None:
        if hasattr(model, "n_features_in_"):
            expected = int(getattr(model, "n_features_in_"))
        elif isinstance(FEATURE_ORDER, (list, tuple)):
            expected = len(FEATURE_ORDER)

    if expected is not None and X.shape[1] != expected:
        # Try to provide helpful context from preprocessing_info.json when available
        expected_features = None
        try:
            if os.path.exists(PREPROC_PATH):
                with open(PREPROC_PATH, "r", encoding="utf-8") as pf:
                    pre = json.load(pf)
                expected_features = pre.get("selected_features") or pre.get("feature_order")
        except Exception:
            expected_features = None

        msg = f"Model expects {expected} features but the extracted input has {X.shape[1]} features."
        if expected_features:
            msg += " The model's expected feature set appears to be different (see preprocessing_info.json)."
        msg += " This usually means you're using a model trained for a different data type (e.g. network-flow features) while uploading a file."
        return jsonify({"ok": False, "error": msg, "expected_features_count": expected, "input_features_count": int(X.shape[1])}), 400

    if scaler:
        try:
            X = scaler.transform(X)
        except Exception as e:
            print("Scaler transform failed:", e)

    if model is None:
        return jsonify({"ok":False,"error":"Model not loaded"}),500

    # Fix compatibility issue before prediction
    _fix_sklearn_compatibility(model)

    try:
        pred_label = None
        proba = None
        if hasattr(model,"predict_proba"):
            proba = model.predict_proba(X).tolist()[0]
            idx = int(np.argmax(proba))
            if encoder:
                try: pred_label = encoder.inverse_transform([idx])[0]
                except: pred_label = model.classes_[idx] if hasattr(model,"classes_") else str(idx)
            else: pred_label = model.classes_[idx] if hasattr(model,"classes_") else str(idx)
        else:
            raw = model.predict(X)
            pred_label = encoder.inverse_transform(raw)[0] if encoder else str(raw[0])
            proba=None

        return jsonify({
            "ok":True,
            "predicted_label": str(pred_label),
            "probabilities": proba,
            "features_used": features_dict
        })

    except Exception as e:
        print("Prediction error:", e)
        return jsonify({"ok":False,"error":f"Prediction failed: {e}"}),500


@app.route("/detect", methods=["POST"])
def detect():
    """Static malware checks for an uploaded PDF/Office file.

    Accepts an uploaded file under the form key `file` (same as /predict) or a
    `path` form field pointing to an existing file on disk (useful for files in uploads/).
    Returns JSON with `findings` list.
    """
    # Accept uploaded file or path
    if "file" in request.files:
        f = request.files["file"]
        if f.filename == "":
            return jsonify({"ok":False, "error":"No file selected"}),400
        filename = secure_filename(f.filename)
        save_path = os.path.join(app.config.get("UPLOAD_FOLDER","uploads"), filename)
        f.save(save_path)
        findings = detect_malware(save_path)
        return jsonify({"ok":True, "file": save_path, "findings": findings})

    path = request.form.get("path")
    if path:
        if not os.path.exists(path):
            return jsonify({"ok":False, "error":"Provided path not found"}),400
        findings = detect_malware(path)
        return jsonify({"ok":True, "file": path, "findings": findings})

    return jsonify({"ok":False, "error":"No file or path provided"}),400


@app.route("/upload", methods=["POST"])
def upload():
    """Compatibility route for the web UI: saves file, runs static detection, and then model prediction.

    Returns JSON fields expected by the front-end: on success returns `attack_type` and `probability` and `features_count`.
    On static-analysis/parsing/dependency errors returns an `error` and `error_type` with `findings` for clarity.
    """
    if "file" not in request.files:
        return jsonify({"error":"No file part"}), 400
    f = request.files["file"]
    if f.filename == "":
        return jsonify({"error":"No file selected"}), 400

    filename = secure_filename(f.filename)
    save_path = os.path.join(app.config.get("UPLOAD_FOLDER", "uploads"), filename)
    f.save(save_path)

    # Run static checks first
    try:
        findings = detect_malware(save_path)
    except Exception as e:
        return jsonify({"error": f"Error analyzing file: {e}", "error_type": "analysis_exception"}), 200

    # Normalize findings: they are strings like "[parsing_error] ..."
    error_type = None
    for fnd in findings:
        if fnd.startswith("[parsing_error]") or fnd.startswith("[io_error]") or fnd.startswith("[analysis_error]"):
            error_type = "parsing_error"
            break
        if fnd.startswith("[dependency]"):
            error_type = "dependency"
            break

    if error_type:
        # Return a helpful error that the UI will show
        return jsonify({
            "ok": False,
            "error": findings[0].split(']',1)[-1].strip(),
            "error_type": error_type,
            "findings": findings
        }), 200

    # No blocking static errors -> run existing feature extraction + prediction (copied from /predict)
    try:
        with open(save_path, "rb") as fh:
            file_bytes = fh.read()

        features_dict = build_features_from_file(save_path, filename, file_bytes)
        X = order_features_dict(features_dict, FEATURE_ORDER)

        # Validate feature count against model expectation (same check as /predict)
        expected = None
        if model is not None:
            if hasattr(model, "n_features_in_"):
                expected = int(getattr(model, "n_features_in_"))
            elif isinstance(FEATURE_ORDER, (list, tuple)):
                expected = len(FEATURE_ORDER)

        if expected is not None and X.shape[1] != expected:
            expected_features = None
            try:
                if os.path.exists(PREPROC_PATH):
                    with open(PREPROC_PATH, "r", encoding="utf-8") as pf:
                        pre = json.load(pf)
                    expected_features = pre.get("selected_features") or pre.get("feature_order")
            except Exception:
                expected_features = None

            msg = f"Model expects {expected} features but the extracted input has {X.shape[1]} features."
            if expected_features:
                msg += " The model's expected feature set appears to be different (see preprocessing_info.json)."
            msg += " This usually means you're using a model trained for a different data type (e.g. network-flow features) while uploading a file."
            return jsonify({"ok": False, "error": msg, "expected_features_count": expected, "input_features_count": int(X.shape[1])}), 400

        if scaler:
            try:
                X = scaler.transform(X)
            except Exception as e:
                print("Scaler transform failed:", e)

        if model is None:
            return jsonify({"error":"Model not loaded"}), 500

        # Fix compatibility issue before prediction
        _fix_sklearn_compatibility(model)

        pred_label = None
        proba = None
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X).tolist()[0]
            idx = int(np.argmax(proba))
            if encoder:
                try:
                    pred_label = encoder.inverse_transform([idx])[0]
                except:
                    pred_label = model.classes_[idx] if hasattr(model, "classes_") else str(idx)
            else:
                pred_label = model.classes_[idx] if hasattr(model, "classes_") else str(idx)
        else:
            raw = model.predict(X)
            pred_label = encoder.inverse_transform(raw)[0] if encoder else str(raw[0])
            proba = None

        return jsonify({
            "attack_type": str(pred_label),
            "probability": proba,
            "features_count": len(features_dict),
            "findings": findings,
            "ok": True
        })

    except Exception as e:
        print("Upload/predict error:", e)
        return jsonify({"error": f"Prediction failed: {e}", "error_type": "prediction_error"}), 200

# ----------------- Run -----------------
if __name__=="__main__":
    app.run(debug=True, port=5000)
