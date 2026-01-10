from app import rf_model, dl_model, scaler, le_target
import pandas as pd
import numpy as np

payload = {
    'skill_counts': 3,
    'GPA': 3.0,
    'experience': 0,
    'has_certification': 1,
    'masters': 0,
    'job_experience': 0,
    'job_domain': 2,  # data
    'cert_type': 0,
    'interest_data': 0
}

X_input = pd.DataFrame([payload])
if scaler is not None and hasattr(scaler, 'feature_names_in_'):
    expected = list(scaler.feature_names_in_)
    for col in expected:
        if col not in X_input.columns:
            X_input[col] = 0
    X_input = X_input[expected]

X_scaled = scaler.transform(X_input) if scaler is not None else X_input.values

print('rf_model present:', rf_model is not None)
print('dl_model present:', dl_model is not None)
print('le_target present:', le_target is not None)

if rf_model is not None:
    try:
        ml_probs = rf_model.predict_proba(X_scaled)[0]
        print('rf_model.classes_:', rf_model.classes_)
        print('rf model probs:', ml_probs)
    except Exception as e:
        print('rf predict_proba failed:', e)
else:
    ml_probs = None

if dl_model is not None:
    try:
        dl_probs = dl_model.predict(X_scaled, verbose=0)[0]
        print('dl model output shape:', dl_probs.shape)
        print('dl model probs:', dl_probs)
    except Exception as e:
        print('dl predict failed:', e)
        dl_probs = None
else:
    dl_probs = None

if ml_probs is None:
    final = dl_probs
elif dl_probs is None:
    final = ml_probs
else:
    final = 0.6 * np.array(ml_probs) + 0.4 * np.array(dl_probs)

print('final combined probs:', final)
idx = int(np.argmax(final))
print('argmax index:', idx)
if le_target is not None:
    try:
        print('le_target.classes_:', list(le_target.classes_))
        print('predicted label (le_target):', le_target.inverse_transform([idx])[0])
    except Exception as e:
        print('le_target inverse failed:', e)
else:
    if rf_model is not None and hasattr(rf_model, 'classes_'):
        print('predicted label (rf classes):', rf_model.classes_[idx])
    else:
        print('predicted label: Generalist')
