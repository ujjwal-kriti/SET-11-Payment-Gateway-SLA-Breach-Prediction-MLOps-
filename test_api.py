from fastapi.testclient import TestClient
from src.api import app
client=TestClient(app)
valid={'requests_per_second':900,'cpu_utilization':72,'pending_requests':450,'upstream_latency':520,'retry_rate':18,'active_instances':8,'cache_hit_rate':65,'promotion_active':1}
def test_health(): assert client.get('/health').status_code==200
def test_valid():
 r=client.post('/predict',json=valid); assert r.status_code in [200]
 assert r.json()['prediction'] in [0,1]
def test_negative_rate(): assert client.post('/predict',json={**valid,'requests_per_second':-3}).status_code==422
def test_cpu_invalid(): assert client.post('/predict',json={**valid,'cpu_utilization':105}).status_code==422
