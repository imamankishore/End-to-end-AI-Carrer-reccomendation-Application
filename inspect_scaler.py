import joblib
s = joblib.load('models/scaler.pkl')
print(type(s))
for attr in ['n_features_in_', 'feature_names_in_', 'scale_', 'mean_']:
    if hasattr(s, attr):
        print(attr, getattr(s, attr))
    else:
        print(attr, 'NOT FOUND')
