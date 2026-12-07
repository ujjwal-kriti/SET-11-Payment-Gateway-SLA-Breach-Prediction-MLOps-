from pathlib import Path
import json
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
R=Path(__file__).resolve().parents[1]; out=R/'artifacts/Set11_MLOps_Report.pdf'; out.parent.mkdir(exist_ok=True)
s=getSampleStyleSheet(); story=[Paragraph('Set 11: Predicting Service-Level Breaches in a Digital Payment Gateway',s['Title']),Spacer(1,10)]
for txt in ['Aim: Create a complete MLOps workflow to classify whether a five-minute interval breaches SLA.',
'Dataset: V1 800 rows seed 42; V2 400 changed-condition rows seed 43. Normalized draws mapped to the requested ranges and integer variables rounded, then normalized values recomputed. Labels use the supplied weighted risk equation plus independent N(0,0.09 squared) noise. record_id excluded from inputs.',
'Split: Per dataset, 60% train, 20% validation, 20% locked test with seed 21 and stratification. Feature transformations are reusable and deterministic; model fitting uses training rows only.',
'Feature engineering: capacity_pressure, retry_latency_load, cache_miss_rate. Compare raw inputs and raw plus derived features.',
'Models: Logistic Regression baseline, Random Forest, HistGradientBoosting; Random Forest leaf size tuning. Validation macro F1 is selection metric; MLflow logs parameters and validation metrics.',
'Automation/serving: Prefect workflow, GitHub Actions CI tests, FastAPI /health and /predict, batch predict.py with --input and --output. Invalid request rate and CPU are rejected.',
'Conclusion: Refer to the actual metrics below after executing the training script. Include MLflow and CI/API screenshots as evidence.']: story.extend([Paragraph(txt,s['BodyText']),Spacer(1,7)])
p=R/'artifacts/locked_test_metrics.json'
if p.exists():
 d=json.loads(p.read_text()); rows=[['Set','Macro F1','Precision macro','Recall macro','Accuracy','Confusion matrix']]
 for k in ['V1','V2','pooled']:
  m=d[k]; rows.append([k,*[f'{m[x]:.4f}' for x in ['macro_f1','precision_macro','recall_macro','accuracy']],str(m['confusion_matrix'])])
 t=Table(rows,repeatRows=1); t.setStyle([('BACKGROUND',(0,0),(-1,0),colors.lightgrey),('GRID',(0,0),(-1,-1),.5,colors.grey)])
 story.extend([Paragraph('Locked test metrics',s['Heading2']),t])
else: story.append(Paragraph('Run src/train.py to populate actual evaluation metrics before submission.',s['Italic']))
SimpleDocTemplate(str(out),pagesize=A4).build(story); print('Created',out)
