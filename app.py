from flask import Flask, request, render_template, jsonify
import pandas as pd
import numpy as np
import joblib
from keras.models import load_model

from utils import skill_gap, hybrid_predict

app = Flask(__name__)

# Attempt to load models; fall back gracefully if files are missing or fail to load
rf_model = None
dl_model = None
scaler = None
le_target = None

try:
    rf_model = joblib.load('models/rf_model.pkl')
except Exception:
    rf_model = None

try:
    dl_model = load_model('models/dl_model.h5')
except Exception:
    dl_model = None

try:
    scaler = joblib.load('models/scaler.pkl')
except Exception:
    scaler = None

try:
    le_target = joblib.load('models/label_encoder.pkl')
except Exception:
    le_target = None


@app.route('/', methods=['GET'])
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    # support both form-encoded and JSON payloads
    data = request.get_json(silent=True) or request.form

    # mapping dictionaries consistent with the training notebook
    # job_domain categories produced by `extract_job_domain`: ['data','software','analytics','cloud','other']
    # LabelEncoder would assign integer codes based on sorted labels -> ['analytics','cloud','data','other','software']
    job_domain_categories = ['analytics', 'cloud', 'data', 'other', 'software']
    job_domain_map = {k: i for i, k in enumerate(job_domain_categories)}

    # cert_type categories from notebook's cert_type(): ['none','data','cloud','web','other']
    # sorted -> ['cloud','data','none','other','web']
    cert_type_categories = ['cloud', 'data', 'none', 'other', 'web']
    cert_type_map = {k: i for i, k in enumerate(cert_type_categories)}

    yes_no_map = {'no': 0, 'yes': 1}

    def map_or_int(val, mapping, default=0):
        if val is None:
            return default
        # accept integers directly
        try:
            if isinstance(val, (int, float)):
                return int(val)
            s = str(val).strip()
            if s.isdigit():
                return int(s)
            return mapping.get(s.lower(), default)
        except Exception:
            return default

    # validate required fields
    required = ['skill_counts', 'GPA', 'experience', 'has_certification', 'masters',
                'job_experience', 'job_domain', 'cert_type', 'skills']
    for f in required:
        if f not in data or data.get(f) in [None, '']:
            return jsonify({'error': f'Missing or empty field: {f}'}), 400

    try:
        X_input = pd.DataFrame([{
            'skill_counts': int(data['skill_counts']),
            'GPA': float(data['GPA']),
            'experience': map_or_int(data.get('experience'), yes_no_map, default=0),
            'has_certification': map_or_int(data.get('has_certification'), yes_no_map, default=0),
            'masters': map_or_int(data.get('masters'), yes_no_map, default=0),
            'job_experience': map_or_int(data.get('job_experience'), yes_no_map, default=0),
            'job_domain': map_or_int(data.get('job_domain'), job_domain_map, default=0),
            'cert_type': map_or_int(data.get('cert_type'), cert_type_map, default=0),
            # some scalers were trained with an extra column; provide sensible default
            'interest_data': float(data.get('interest_data', 0))
        }])
    except Exception as e:
        return jsonify({'error': 'Invalid numeric inputs', 'detail': str(e)}), 400

    # If scaler is available, scale; otherwise use X_input as-is
    try:
        # ensure columns order matches scaler if available
        if scaler is not None and hasattr(scaler, 'feature_names_in_'):
            expected = list(scaler.feature_names_in_)
            for col in expected:
                if col not in X_input.columns:
                    X_input[col] = 0
            X_input = X_input[expected]

        if scaler is not None:
            X_scaled = scaler.transform(X_input)
        else:
            # ensure consistent 2D numpy array
            X_scaled = X_input.values
    except Exception as e:
        return jsonify({'error': 'Scaling failed', 'detail': str(e)}), 500

    # Try hybrid prediction using available models. If no models available, use simple rule-based fallback.
    career = None
    confidence = 0.0
    rf_probs = None
    dl_probs = None
    final_probs = None
    try:
        if rf_model is None and dl_model is None:
            # basic heuristic fallback
            sc = int(X_input.iloc[0]['skill_counts'])
            gpa = float(X_input.iloc[0]['GPA'])
            if sc >= 6 and gpa >= 3.0:
                career = 'Software Engineer'
                confidence = 60.0
            elif sc >= 4:
                career = 'Data Scientist'
                confidence = 50.0
            else:
                career = 'Generalist'
                confidence = 40.0
        else:
            # get individual model probabilities when available
            if rf_model is not None:
                try:
                    rf_probs = rf_model.predict_proba(X_scaled)[0].tolist()
                except Exception:
                    rf_probs = None

            if dl_model is not None:
                try:
                    dl_probs = dl_model.predict(X_scaled, verbose=0)[0].tolist()
                except Exception:
                    dl_probs = None

            # combine
            if rf_probs is None and dl_probs is None:
                raise ValueError('No model outputs')
            if rf_probs is None:
                final_probs = dl_probs
            elif dl_probs is None:
                final_probs = rf_probs
            else:
                import numpy as _np
                final_probs = (0.6 * _np.array(rf_probs) + 0.4 * _np.array(dl_probs)).tolist()

            idx = int(_np.argmax(final_probs)) if final_probs is not None else 0
            if le_target is not None:
                try:
                    career = le_target.inverse_transform([idx])[0]
                except Exception:
                    # fallback to rf_model classes if present
                    if rf_model is not None and hasattr(rf_model, 'classes_'):
                        career = rf_model.classes_[idx]
                    else:
                        career = 'Generalist'
            else:
                if rf_model is not None and hasattr(rf_model, 'classes_'):
                    career = rf_model.classes_[idx]
                else:
                    career = 'Generalist'

            confidence = round(float(final_probs[idx]) * 100, 2)
    except Exception as e:
        # last resort fallback
        career = 'Generalist'
        confidence = 30.0

    # skill gap analysis
    user_skills = [s.strip().lower() for s in str(data.get('skills', '')).split(',') if s.strip()]
    missing = skill_gap(user_skills, career)

    resp = {
        'predicted_career': career,
        'confidence': confidence,
        'missing_skills': missing
    }
    # include per-model probabilities for debugging/UI
    if rf_probs is not None:
        resp['rf_probs'] = rf_probs
    if dl_probs is not None:
        resp['dl_probs'] = dl_probs
    if final_probs is not None:
        resp['final_probs'] = final_probs
    # include class labels (best-effort) so UI can annotate probabilities
    classes = None
    if le_target is not None and hasattr(le_target, 'classes_'):
        classes = list(le_target.classes_)
    elif rf_model is not None and hasattr(rf_model, 'classes_'):
        classes = list(rf_model.classes_)
    if classes is not None:
        resp['classes'] = classes

    return jsonify(resp)


if __name__ == '__main__':
    app.run(debug=True)