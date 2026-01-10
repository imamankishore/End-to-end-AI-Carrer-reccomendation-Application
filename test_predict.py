from app import app
import json

client = app.test_client()
payload = {
    'skill_counts': 3,
    'GPA': 3.0,
    'experience': 0,
    'has_certification': 0,
    'masters': 0,
    'job_experience': 0,
    'job_domain': 0,
    'cert_type': 0,
    'skills': 'python,sql'
}
resp = client.post('/predict', json=payload)
print('STATUS:', resp.status_code)
print(resp.get_data(as_text=True))
