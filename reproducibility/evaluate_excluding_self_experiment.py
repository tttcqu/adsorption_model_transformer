from pathlib import Path
import pandas as pd,numpy as np,json
r=Path(__file__).resolve().parent/'outputs_seed242';out=r/'evaluation_excluding_self_experiment';out.mkdir(exist_ok=True)
def metrics(d):
 y=d.abs_loading_molkg.to_numpy();p=d.prediction_molkg.to_numpy();s=((y-y.mean())**2).sum();return dict(n=len(d),mae=float(abs(y-p).mean()),rmse=float(np.sqrt(((y-p)**2).mean())),r2=float(1-((y-p)**2).sum()/s) if s else None)
records=[];groups=[];audit=[]
for split in ['train','val','test']:
 d=pd.read_csv(r/split/'predictions.csv.gz');excluded=d.data_origin.eq('self_experiment');clean=d[~excluded].copy();records.append(dict(split=split,**metrics(clean)));audit.append(dict(split=split,original_n=len(d),excluded_self_experiment_n=int(excluded.sum()),retained_n=len(clean)))
 if split=='test':
  clean.to_csv(out/'test_predictions_excluding_self_experiment.csv.gz',index=False)
  d[excluded].to_csv(out/'self_experiment_test_predictions_separate.csv',index=False)
  pd.DataFrame([metrics(d[excluded])]).to_csv(out/'self_experiment_test_metrics_separate.csv',index=False)
  for col in ['gas_key','framework_type','data_origin']:
   for value,g in clean.groupby(col):groups.append(dict(subset=col,value=value,**metrics(g)))
pd.DataFrame(records).to_csv(out/'metrics_all_splits_excluding_self_experiment.csv',index=False);pd.DataFrame([x for x in records if x['split']=='test']).to_csv(out/'test_metrics_excluding_self_experiment.csv',index=False);pd.DataFrame(groups).to_csv(out/'test_metrics_by_group.csv',index=False);pd.DataFrame(audit).to_csv(out/'exclusion_audit.csv',index=False)
(out/'README.txt').write_text('Reporting excludes rows with data_origin=self_experiment. Predictions and original split assignments are unchanged. Train metrics also supplied with self-experiment excluded for consistent reporting. Original metrics files remain unmodified. Self-experiment evaluation is separate.\n',encoding='utf8')
print(pd.DataFrame(records).to_string(index=False));print(pd.DataFrame(audit).to_string(index=False))
