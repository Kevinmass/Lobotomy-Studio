from fastapi.testclient import TestClient
from apps.api.main import app

client = TestClient(app)
resp = client.post('/generate', json={'prompt':'test cat','async_mode': False})
print('status', resp.status_code)
print('body', resp.text)
print('headers', resp.headers)
