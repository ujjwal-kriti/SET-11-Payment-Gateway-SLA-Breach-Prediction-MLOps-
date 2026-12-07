import requests
url='http://127.0.0.1:8000/predict'
good1={'requests_per_second':900,'cpu_utilization':72,'pending_requests':450,'upstream_latency':520,'retry_rate':18,'active_instances':8,'cache_hit_rate':65,'promotion_active':1}
good2={'requests_per_second':250,'cpu_utilization':28,'pending_requests':40,'upstream_latency':90,'retry_rate':2,'active_instances':16,'cache_hit_rate':88,'promotion_active':0}
bad={**good1,'requests_per_second':-5}
for name,p in [('valid1',good1),('valid2',good2),('invalid',bad)]:
 r=requests.post(url,json=p); print(name,r.status_code,r.text)
