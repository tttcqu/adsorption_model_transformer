"""V6: report TEST metrics on 198 points; show the 2 training anchors separately."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model import EquationGuidedTransformer
from prepared_data import load_master,sha256

HERE=Path(__file__).resolve().parent
def metric(s):
 y=s.loading_molkg.to_numpy(float);p=s.prediction_molkg.to_numpy(float);err=p-y
 den=np.sum((y-y.mean())**2)
 return dict(n=len(s),mae=float(abs(err).mean()),rmse=float(np.sqrt(np.mean(err**2))),
  r2=float(1-np.sum(err**2)/den) if len(s)>1 and den>0 else np.nan)
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--checkpoint',type=Path,required=True)
 parser.add_argument('--allow-smoke',action='store_true')
 a=parser.parse_args();ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
 cfg=ck['config'];assert a.allow_smoke or cfg['hidden']==192,'Smoke checkpoint is not a formal model'
 assert cfg['master_sha256']==sha256(HERE/'data/master_11gas.csv.gz')
 assert cfg['model_sha256']==sha256(HERE/'model.py') and cfg['init_encoder_sha256'] is None
 torch.set_num_threads(4)
 groups=ck['groups'];data,_=load_master(HERE/'data/master_11gas.csv.gz')
 d=pd.read_csv(HERE/'data/self_experiment_all_200_points.csv')
 assert len(d)==200 and d.evaluation_role.eq('train_curve').sum()==46
 model=EquationGuidedTransformer(groups,hidden=cfg['hidden'],heads=cfg['heads'],layers=cfg['layers'],
  decoder_layers=cfg['decoder_layers'],grid_min_log_pa=cfg['fixed_pressure_log10_pa'][0],
  grid_max_log_pa=cfg['fixed_pressure_log10_pa'][1],grid_intervals=cfg['fixed_intervals'])
 model.load_state_dict(ck['model'],strict=True);model.eval();d['prediction_molkg']=np.nan
 for sid,s in d.groupby('series_id',sort=False):
  template=data[(data.data_origin=='self_experiment')&(data.nist_curve_id=='SELFEXP:'+sid)].iloc[0]
  p=s.pressure_Pa.to_numpy(float);positive=p>0;q=np.zeros(len(s));batch={}
  for group,cols in groups.items():
   mu,sd=ck['stats'][group];raw=template[cols].to_numpy(dtype=np.float32)
   batch[group]=torch.tensor(((raw-mu)/sd)[None,:],dtype=torch.float32)
  batch['pressure']=torch.tensor(np.log10(p[positive])[None,:],dtype=torch.float32)
  batch['mask']=torch.ones_like(batch['pressure'],dtype=torch.bool)
  with torch.inference_mode():pred=model(batch)
  q[positive]=pred['pred_log1p'][0].expm1().numpy();d.loc[s.index,'prediction_molkg']=q
 assert np.isfinite(d.prediction_molkg).all()
 d['residual_molkg']=d.prediction_molkg-d.loading_molkg
 out=a.checkpoint.parent/('self_experiment_SMOKE_ONLY' if cfg['hidden']!=192 else 'self_experiment_test')
 out.mkdir(exist_ok=True)
 d.to_csv(out/'predictions_all_with_roles.csv',index=False)
 test=d[d.evaluation_role.eq('test')];anchors=d[d.evaluation_role.eq('train_curve')]
 assert len(test)==154 and len(anchors)==46
 test.to_csv(out/'predictions_test.csv',index=False)
 anchors.to_csv(out/'predictions_training_curve.csv',index=False)
 results=[]
 for sid,s in test.groupby('series_id',sort=False):results.append(dict(scope=sid,seed=cfg['seed'],**metric(s)))
 results += [dict(scope='all_154_test_points',seed=cfg['seed'],**metric(test)),
  dict(scope='Ar_N2_121_test_points',seed=cfg['seed'],**metric(test[test.gas_key.isin(['Ar','N2'])]))]
 pd.DataFrame(results).to_csv(out/'metrics.csv',index=False)
 am=[dict(scope=sid,seed=cfg['seed'],**metric(s)) for sid,s in anchors.groupby('series_id',sort=False)]
 pd.DataFrame(am).to_csv(out/'training_curve_metrics_NOT_TEST.csv',index=False)
 fig,axs=plt.subplots(2,4,figsize=(16,8),layout='constrained')
 for ax,(sid,s) in zip(axs.flat,d.groupby('series_id',sort=False)):
  is_train=s.evaluation_role.eq('train_curve').all()
  m=next(x for x in (am if is_train else results) if x['scope']==sid)
  metric_label='Train' if is_train else 'Test'
  s=s.sort_values('pressure_Pa');held=s[s.evaluation_role.eq('test')];known=s[s.evaluation_role.eq('train_curve')]
  ax.plot(s.pressure_Pa/1e5,s.prediction_molkg,label='Prediction')
  ax.scatter(held.pressure_Pa/1e5,held.loading_molkg,s=16,color='#c74436',label='Test experiment')
  if len(known):ax.scatter(known.pressure_Pa/1e5,known.loading_molkg,s=24,marker='o',color='#df9b17',edgecolors='black',linewidth=.5,label='Training curve',zorder=5)
  ax.set(title=f'{sid}\n{metric_label} R2={m["r2"]:.4f}, n={m["n"]}',xlabel='Pressure (bar)',ylabel='Loading (mol/kg)');ax.grid(alpha=.15)
  if len(known):ax.legend(fontsize=8)
 axs.flat[7].axis('off');axs.flat[7].legend(*axs.flat[0].get_legend_handles_labels(),loc='center')
 fig.suptitle('SMOKE ONLY' if cfg['hidden']!=192 else f'UiO-66 Ar training curve, seed {cfg["seed"]}; test metrics exclude training curve')
 fig.savefig(out/'comparison.png',dpi=180);plt.close(fig)
 print(pd.DataFrame(results).to_string(index=False))
if __name__=='__main__':main()
