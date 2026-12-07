from pathlib import Path
import json, joblib, mlflow, mlflow.sklearn
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import f1_score,precision_score,recall_score,accuracy_score,confusion_matrix
from src.features import RAW,DERIVED,engineer
ROOT=Path(__file__).resolve().parents[1]; (ROOT/'artifacts').mkdir(exist_ok=True); (ROOT/'data/processed').mkdir(exist_ok=True)
def split(df):
    tr,tmp=train_test_split(df,test_size=.4,random_state=21,stratify=df.sla_breach)
    va,te=train_test_split(tmp,test_size=.5,random_state=21,stratify=tmp.sla_breach)
    return tr,va,te
def pipe(model,feat):
    class Transform:
        pass
    from sklearn.base import BaseEstimator,TransformerMixin
    class FT(BaseEstimator,TransformerMixin):
        def fit(self,X,y=None): return self
        def transform(self,X):
            q=engineer(pd.DataFrame(X,columns=RAW))
            return q[(RAW if feat=='raw' else RAW+DERIVED)].to_numpy()
    steps=[('features',FT())]
    if isinstance(model,LogisticRegression): steps.append(('scale',StandardScaler()))
    steps.append(('model',model)); return Pipeline(steps)
def score(y,p):
    return {'macro_f1':float(f1_score(y,p,average='macro',zero_division=0)),
    'precision_macro':float(precision_score(y,p,average='macro',zero_division=0)),
    'recall_macro':float(recall_score(y,p,average='macro',zero_division=0)),
    'accuracy':float(accuracy_score(y,p)),'confusion_matrix':confusion_matrix(y,p).tolist()}
def main():
    mlflow.set_tracking_uri((ROOT/'mlruns').as_uri()); mlflow.set_experiment('Set11-SLA')
    ds={v:pd.read_csv(ROOT/f'data/raw/{v}.csv') for v in ['V1','V2']}
    splits={v:split(d) for v,d in ds.items()}
    for v,(tr,va,te) in splits.items():
        for label,part in zip(['train','validation','test'],[tr,va,te]):
            feat=engineer(part[RAW]); pd.concat([part[['record_id','sla_breach']].reset_index(drop=True),feat.reset_index(drop=True)],axis=1).to_csv(ROOT/f'data/processed/{v}_{label}_features.csv',index=False)
    candidates=[]; algos={
      'LogisticRegression':LogisticRegression(max_iter=1200,class_weight='balanced',random_state=21),
      'RandomForest':RandomForestClassifier(n_estimators=220,min_samples_leaf=2,class_weight='balanced',random_state=21,n_jobs=-1),
      'HistGradientBoosting':HistGradientBoostingClassifier(max_iter=180,learning_rate=.08,max_leaf_nodes=15,random_state=21)}
    for v,(tr,va,te) in splits.items():
      for name,model in algos.items():
       for feat in ['raw','raw_plus_derived']:
        p=pipe(model,feat); p.fit(tr[RAW],tr.sla_breach); pred=p.predict(va[RAW]); m=score(va.sla_breach,pred)
        with mlflow.start_run(run_name=f'{v}_{name}_{feat}'):
          mlflow.log_params({'data_version':v,'algorithm':name,'feature_set':feat,'split_seed':21})
          mlflow.log_metrics({k:x for k,x in m.items() if k!='confusion_matrix'})
          mlflow.log_dict({'confusion_matrix':m['confusion_matrix']},'val_confusion.json')
        candidates.append((m['macro_f1'],v,name,feat,model))
    # Tune RF leaf sizes on validation, track as experiments
    for v,(tr,va,te) in splits.items():
      for leaf in [1,3,5]:
        model=RandomForestClassifier(n_estimators=250,max_depth=15,min_samples_leaf=leaf,class_weight='balanced',random_state=21,n_jobs=-1)
        p=pipe(model,'raw_plus_derived'); p.fit(tr[RAW],tr.sla_breach); m=score(va.sla_breach,p.predict(va[RAW]))
        with mlflow.start_run(run_name=f'{v}_RF_tuned_leaf{leaf}'):
          mlflow.log_params({'data_version':v,'algorithm':'RandomForest_tuned','min_samples_leaf':leaf,'feature_set':'raw_plus_derived'})
          mlflow.log_metrics({k:x for k,x in m.items() if k!='confusion_matrix'})
        candidates.append((m['macro_f1'],v,'RandomForest_tuned','raw_plus_derived',model))
    pd.DataFrame([{'validation_macro_f1':a,'version':b,'model':c,'feature_set':d} for a,b,c,d,e in candidates]).sort_values('validation_macro_f1',ascending=False).to_csv(ROOT/'artifacts/validation_model_comparison.csv',index=False)
    best=max(candidates,key=lambda z:z[0]); _,v,name,feat,model=best
    pooled=pd.concat([splits['V1'][0],splits['V2'][0]],ignore_index=True); final=pipe(model,feat); final.fit(pooled[RAW],pooled.sla_breach)
    joblib.dump(final,ROOT/'artifacts/final_pipeline.joblib')
    report={}
    for v in ['V1','V2']:
      te=splits[v][2]; report[v]=score(te.sla_breach,final.predict(te[RAW]))
      base=pipe(LogisticRegression(max_iter=1200,class_weight='balanced',random_state=21),'raw')
      base.fit(splits[v][0][RAW],splits[v][0].sla_breach); report[v]['baseline_logistic']=score(te.sla_breach,base.predict(te[RAW]))
    te=pd.concat([splits['V1'][2],splits['V2'][2]]); report['pooled']=score(te.sla_breach,final.predict(te[RAW]))
    report['selected_model']={'algorithm':name,'feature_set':feat,'chosen_validation_version':v}
    (ROOT/'artifacts/locked_test_metrics.json').write_text(json.dumps(report,indent=2))
    with mlflow.start_run(run_name='registered_final_model'):
      mlflow.log_params({'selected_model':name,'feature_set':feat})
      mlflow.log_dict(report,'locked_test_metrics.json')
      mlflow.sklearn.log_model(final,'model',registered_model_name='Set11PaymentGatewayBestModel')
    print('Pipeline saved; test metrics:',json.dumps(report,indent=2))
if __name__=='__main__': main()
