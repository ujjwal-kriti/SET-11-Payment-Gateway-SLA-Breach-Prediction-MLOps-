import pandas as pd
RAW=['requests_per_second','cpu_utilization','pending_requests','upstream_latency','retry_rate','active_instances','cache_hit_rate','promotion_active']
DERIVED=['capacity_pressure','retry_latency_load','cache_miss_rate']
def engineer(X):
    x=X[RAW].copy()
    a=(x.requests_per_second-50)/1950; b=(x.cpu_utilization-10)/90
    c=x.pending_requests/1500; d=(x.upstream_latency-50)/850
    e=x.retry_rate/35; f=(x.active_instances-2)/18; g=(x.cache_hit_rate-10)/85
    x['capacity_pressure']=(a+b+c)/(.25+f)
    x['retry_latency_load']=e*d
    x['cache_miss_rate']=1-g
    return x
