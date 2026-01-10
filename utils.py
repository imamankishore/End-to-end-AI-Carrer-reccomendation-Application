import numpy as np

career_skill_map = {
    'Software Engineer': ['python', 'java', 'oops', 'system design'],
    'Data Scientist': ['python', 'sql', 'statistics', 'machine learning'],
    'Generalist': ['communication', 'teamwork', 'problem solving']
}


def skill_gap(user_skills, career):
    # return missing skills for a career; if career unknown, return empty list
    req = career_skill_map.get(career)
    if not req:
        return []
    required = set([s.lower() for s in req])
    user = set([s.lower() for s in user_skills])
    return list(required - user)


def hybrid_predict(X_scaled, rf_model, dl_model, le_target):
    # combine probabilities from rf_model and dl_model when available
    try:
        ml_probs = None
        dl_probs = None

        if rf_model is not None:
            ml_probs = rf_model.predict_proba(X_scaled)[0]

        if dl_model is not None:
            # keras models may return logits or probs depending on final activation
            dl_probs = dl_model.predict(X_scaled, verbose=0)[0]

        if ml_probs is None and dl_probs is None:
            raise ValueError('No models available for prediction')

        if ml_probs is None:
            final_probs = dl_probs
        elif dl_probs is None:
            final_probs = ml_probs
        else:
            # align shapes if necessary; prefer ml weight slightly higher
            final_probs = 0.6 * np.array(ml_probs) + 0.4 * np.array(dl_probs)

        idx = int(np.argmax(final_probs))

        if le_target is not None:
            career = le_target.inverse_transform([idx])[0]
        else:
            # best effort: if classifier has classes_ attribute
            if rf_model is not None and hasattr(rf_model, 'classes_'):
                career = rf_model.classes_[idx]
            else:
                career = 'Generalist'

        confidence = round(float(final_probs[idx]) * 100, 2)
        return career, confidence

    except Exception as e:
        # bubble up as generic failure to calling code which will fallback
        raise
