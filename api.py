from pathlib import Path
import joblib,pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel,Field,model_validator
ROOT=Path(__file__).resolve().parents[1]; MODEL=ROOT/'artifacts/final_pipeline.joblib'
app=FastAPI(title='Payment Gateway SLA Predictor')
class Inputs(BaseModel):
 requests_per_second:int=Field(ge=50,le=2000)
 cpu_utilization:float=Field(ge=10,le=100)
 pending_requests:int=Field(ge=0,le=1500)
 upstream_latency:float=Field(ge=50,le=900)
 retry_rate:float=Field(ge=0,le=35)
 active_instances:int=Field(ge=2,le=20)
 cache_hit_rate:float=Field(ge=10,le=95)
 promotion_active:int=Field(ge=0,le=1)
 @model_validator(mode='after')
 def binary(self):
  if self.promotion_active not in [0,1]: raise ValueError('promotion_active must be 0 or 1')
  return self
@app.get('/health')
def health(): return {'status':'healthy','model_loaded':MODEL.exists()}
@app.post('/predict')
def predict(x:Inputs):
 if not MODEL.exists(): return {'error':'Train model first'}
 p=int(joblib.load(MODEL).predict(pd.DataFrame([x.model_dump()]))[0])
 return {'prediction':p,'result':'SLA Breach Risk' if p==1 else 'Service Stable'}
