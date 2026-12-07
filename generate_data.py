from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
(ROOT/'data/raw').mkdir(parents=True,exist_ok=True)
def generate(n,seed,changed):
    r=np.random.default_rng(seed); z=r.uniform(0,1,(n,8))
    if changed:
        for j in [0,2,4,3]: z[:,j]=r.uniform(.25,1,n)
    req=np.rint(50+z[:,0]*1950).astype(int); cpu=10+z[:,1]*90
    pend=np.rint(z[:,2]*1500).astype(int); lat=50+z[:,3]*850
    retry=z[:,4]*35; inst=np.rint(2+z[:,5]*18).astype(int)
    cache=10+z[:,6]*85; promo=r.binomial(1,.5,n).astype(int)
    a=(req-50)/1950; b=(cpu-10)/90; c=pend/1500; d=(lat-50)/850
    e=retry/35; f=(inst-2)/18; g=(cache-10)/85; h=promo
    risk=.16*a+.14*b+.13*c+.14*d+.10*e+.11*(1-f)+.09*(1-g)+.05*h+.17*a*e
    y=((risk+r.normal(0,.09,n))>=.55).astype(int)
    return pd.DataFrame({'record_id':[f'V{2 if changed else 1}_{i+1:04d}' for i in range(n)],
      'requests_per_second':req,'cpu_utilization':np.round(cpu,4),'pending_requests':pend,
      'upstream_latency':np.round(lat,4),'retry_rate':np.round(retry,4),'active_instances':inst,
      'cache_hit_rate':np.round(cache,4),'promotion_active':promo,'sla_breach':y})
if __name__=='__main__':
    generate(800,42,False).to_csv(ROOT/'data/raw/V1.csv',index=False)
    generate(400,43,True).to_csv(ROOT/'data/raw/V2.csv',index=False)
    print('Generated V1.csv and V2.csv')
