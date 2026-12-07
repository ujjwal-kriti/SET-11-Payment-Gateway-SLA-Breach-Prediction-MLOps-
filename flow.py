from prefect import flow,task
from src.generate_data import generate
from src.train import main
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
@task
def create_data():
 (ROOT/'data/raw').mkdir(parents=True,exist_ok=True)
 generate(800,42,False).to_csv(ROOT/'data/raw/V1.csv',index=False)
 generate(400,43,True).to_csv(ROOT/'data/raw/V2.csv',index=False)
@task
def train_eval(): main()
@flow(name='Set11-MLOps-Pipeline')
def pipeline():
 create_data(); train_eval()
if __name__=='__main__': pipeline()
