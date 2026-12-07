import argparse,joblib,pandas as pd
from pathlib import Path
from src.features import RAW
ROOT=Path(__file__).resolve().parents[1]
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--input',required=True); ap.add_argument('--output',required=True); a=ap.parse_args()
 d=pd.read_csv(a.input); missing=[c for c in RAW if c not in d]
 if missing: raise ValueError(f'Missing columns: {missing}')
 m=joblib.load(ROOT/'artifacts/final_pipeline.joblib'); y=m.predict(d[RAW]).astype(int)
 ids=d.record_id if 'record_id' in d else [f'row{i+1}' for i in range(len(d))]
 pd.DataFrame({'record_id':ids,'prediction':y}).to_csv(a.output,index=False)
if __name__=='__main__':main()
