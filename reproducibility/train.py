import argparse,json,random,os,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from scipy.optimize import minimize_scalar
from prepared_data import load_master,sha256,CURVE_KEYS
from legacy_components import IsothermCurveDataset,collate_curves,standardization_stats,seed_everything,move_batch
from model import EquationGuidedTransformer,TYPES,loss_fn

HERE=Path(__file__).resolve().parent
def collate(samples):
    b=collate_curves(samples)
    b['label']=torch.tensor([x['label'] for x in samples],dtype=torch.long)
    b['type_train']=torch.tensor([x['type_train'] for x in samples],dtype=torch.bool)
    b['type_weight']=torch.tensor([x['type_weight'] for x in samples],dtype=torch.float32)
    return b
def metrics(d):
    y=d.abs_loading_molkg;p=d.prediction_molkg
    return {'n':len(d),'mae':mean_absolute_error(y,p),'rmse':float(np.sqrt(mean_squared_error(y,p))),'r2':r2_score(y,p)}
def metric_records(d,split):
    rec=[{'split':split,'subset':'overall','value':'','n':len(d),**metrics(d)}]
    for col in ['gas_key','framework_type','data_origin']:
        for val,g in d.groupby(col):
            rec.append({'split':split,'subset':col,'value':val,'n':len(g),**metrics(g)})
    for (origin,gas),g in d.groupby(['data_origin','gas_key']):
        rec.append({'split':split,'subset':'data_origin+gas_key','value':f'{origin}|{gas}','n':len(g),**metrics(g)})
    return rec
def calibrate(routes):
    d=routes[(routes.calibration_holdout)&(routes.label>=0)].copy(); logits=d[[f'logit_{t}' for t in TYPES]].to_numpy(); y=d.label.to_numpy(int)
    if len(d)<2:return 1.0,{'confidence':1.0,'margin':1.0,'calibration_accepted':0,'calibration_precision':None,'temperature':1.0,'calibration_curves':len(d),'raw_accuracy':None}
    def nll(logt):
        z=logits/np.exp(logt);z-=z.max(1,keepdims=True);p=np.exp(z);p/=p.sum(1,keepdims=True);return -np.log(p[np.arange(len(y)),y].clip(1e-12)).mean()
    temp=float(np.exp(minimize_scalar(nll,bounds=(-3,3),method='bounded').x));z=logits/temp;z-=z.max(1,keepdims=True);p=np.exp(z);p/=p.sum(1,keepdims=True)
    order=np.sort(p,axis=1);conf=order[:,-1];margin=order[:,-1]-order[:,-2];correct=p.argmax(1)==y;best=None
    for ct in np.unique(np.quantile(conf,np.linspace(0,.95,40))):
        for mt in np.unique(np.quantile(margin,np.linspace(0,.95,40))):
            keep=(conf>=ct)&(margin>=mt);n=int(keep.sum())
            if n>=50 and correct[keep].mean()>=.8 and (best is None or n>best['calibration_accepted']):best={'confidence':float(ct),'margin':float(mt),'calibration_accepted':n,'calibration_precision':float(correct[keep].mean())}
    if best is None:best={'confidence':1.,'margin':1.,'calibration_accepted':0,'calibration_precision':None}
    return temp,best|{'temperature':temp,'calibration_curves':len(d),'raw_accuracy':float(correct.mean())}
@torch.no_grad()
def predict(model,loader,device,frame,out=None,temperature=1.0,thresholds=None):
    model.eval(); rows=[];routes=[]
    for batch in loader:
        b=move_batch(batch,device);o=model(b);m=b['mask']; calibrated=(o['route_logits']/temperature).softmax(-1)
        rows.append(pd.DataFrame({'row_index':b['row_index'][m].cpu().numpy(),'prediction_molkg':o['pred_log1p'][m].expm1().cpu().numpy()}))
        for j in range(len(b['lengths'])):
            vals=calibrated[j]; top=torch.topk(vals,2); conf=float(top.values[0]); margin=float(top.values[0]-top.values[1])
            certain=thresholds is not None and conf>=thresholds['confidence'] and margin>=thresholds['margin']
            k=int(o['selected'][j]);raw=o['raw_params'][j,k];aff1=float(model._positive(raw[1]).item())
            site_weight=float(raw[0].sigmoid().item()) if TYPES[k]=='dual_site_langmuir' else np.nan
            aff2=float(model._positive(raw[3]).item()) if TYPES[k]=='dual_site_langmuir' else np.nan
            exponent=float((.2+4.8*raw[2].sigmoid()).item()) if TYPES[k] in ['sips_hill','toth'] else np.nan
            r={'row_index':int(b['row_index'][j,0]),'predicted_type':TYPES[int(o['selected'][j])],
               'reported_type':TYPES[int(o['selected'][j])] if certain else 'uncertain','type_confidence':conf,
               'type_margin':margin,'label':int(b['label'][j]),'calibration_holdout':bool((not b['type_train'][j].item()) and b['label'][j].item()>=0),
               'correction_min':float(o['correction_factor'][j,:b['lengths'][j]].min()),
               'correction_max':float(o['correction_factor'][j,:b['lengths'][j]].max()),
               'shape_adjustment_min':float(o['shape_adjustment'][j,:b['lengths'][j]].min()),
               'shape_adjustment_max':float(o['shape_adjustment'][j,:b['lengths'][j]].max()),
               'shape_strength':float(o['shape_strength'][j]),
               'affinity_1_per_bar':aff1,'dual_site_weight':site_weight,'second_affinity_1_per_bar':aff2,'shape_exponent':exponent}
            r.update({f'prob_{t}':float(vals[i]) for i,t in enumerate(TYPES)});routes.append(r)
            r.update({f'logit_{t}':float(o['route_logits'][j,i]) for i,t in enumerate(TYPES)})
    pred=pd.concat(rows).set_index('row_index');d=frame.join(pred,how='inner');assert len(d)==len(frame)
    if out:
        export_columns=CURVE_KEYS+['framework_type','data_origin','pressure_Pa','abs_loading_molkg','split','prediction_molkg']
        export_columns += [c for c in ['nist_curve_id','nist_isotherm_basename','nist_material_name',
                                        'nist_material_hashkey','nist_experimental_doi','nist_match_grade',
                                        'nist_adsorption_basis','nist_pressure_basis','nist_cif_file'] if c in d.columns]
        d[export_columns].to_csv(out/'predictions.csv.gz',index=False)
        rr=pd.DataFrame(routes).set_index('row_index').join(frame[CURVE_KEYS]);rr.to_csv(out/'curve_types.csv',index=False)
        rec=[{'subset':'overall',**metrics(d)}]
        for col in ['gas_key','framework_type','data_origin']:
            for val,g in d.groupby(col):rec.append({'subset':col,'value':val,**metrics(g)})
        for (origin,gas),g in d.groupby(['data_origin','gas_key']):
            rec.append({'subset':'data_origin+gas_key','value':f'{origin}|{gas}',**metrics(g)})
        pd.DataFrame(rec).to_csv(out/'metrics.csv',index=False)
    return metrics(d)

def main():
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--cpu',action='store_true');p.add_argument('--resume',action='store_true')
    p.add_argument('--epochs',type=int,default=200);p.add_argument('--batch-size',type=int,default=128);p.add_argument('--workers',type=int,default=2);p.add_argument('--threads',type=int,default=4)
    p.add_argument('--init-encoder',type=Path,default=HERE/'pretrained/old_best.pt')
    p.add_argument('--freeze-encoder-epochs',type=int,default=10)
    p.add_argument('--output-dir',type=Path,default=None)
    p.add_argument('--no-early-stop',action='store_true')
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args();a.init_encoder=None;a.freeze_encoder_epochs=0;seed_everything(a.seed);torch.set_num_threads(a.threads)
    print('UiO-66 Ar self-experiment in train, remaining self-experiment in test; random initialization.',flush=True)
    device=torch.device('cuda' if torch.cuda.is_available() and not(a.cpu or a.smoke) else 'cpu')
    out=(a.output_dir if a.output_dir.is_absolute() else HERE/a.output_dir) if a.output_dir else HERE/(f'outputs_smoke_seed{a.seed}' if a.smoke else f'outputs_seed{a.seed}')
    out.mkdir(parents=True,exist_ok=True)
    data,groups=load_master(HERE/'data/master_11gas.csv.gz')
    labels=pd.read_csv(HERE/'data/reliable_labels_for_transformer.csv')
    # Erase cached public fields before constructing any training dataset.
    data['teacher_shape']=np.nan;data['teacher_reliability']=np.nan;data['shape_prior_at_p']=0.
    if a.smoke:
        ids=list(data[['framework_id','framework_type','split']].drop_duplicates().groupby(['split','framework_type'],group_keys=False).head(1).framework_id)
        ids+=list(labels.framework_id.drop_duplicates().head(4))
        high_pressure=data[
            data['data_origin'].astype(str).str.startswith('raspa_simulation_high_pressure_50_100bar_')
            & data['framework_type'].eq('mof') & data['pressure_Pa'].ge(5e6)
        ]
        high_pressure_ids=(high_pressure.groupby(['split','gas_key']).framework_id.first().tolist())
        ids+=high_pressure_ids
        ids+=list(data.loc[data.evaluation_role.eq('train_curve'),'framework_id'].unique())
        data=data[data.framework_id.isin(ids)].copy()
    data=data.reset_index(drop=True)
    trainkeys=data[data.split.eq('train')][CURVE_KEYS].drop_duplicates()
    labels=labels.merge(trainkeys,on=CURVE_KEYS,validate='one_to_one')
    # Framework-level calibration holdout is never used by the type loss, but remains in uptake training.
    labelled_frameworks=np.array(sorted(labels.framework_id.unique()));rng=np.random.default_rng(42);rng.shuffle(labelled_frameworks)
    ncal=max(1,int(round(.15*len(labelled_frameworks))));calibration_frameworks=set(labelled_frameworks[:ncal])
    labels['calibration_holdout']=labels.framework_id.isin(calibration_frameworks)
    train_type=labels[~labels.calibration_holdout]
    counts=train_type.groupby(['gas_key','model']).size();base=float(np.median(counts)) if len(counts) else 1.
    labels['type_weight']=[float(np.clip(np.sqrt(base/counts.get((r.gas_key,r.model),1)),.25,4)) for _,r in labels.iterrows()]
    labelmap={tuple(r[k] for k in CURVE_KEYS):(TYPES.index(r.model),not r.calibration_holdout,r.type_weight) for _,r in labels.iterrows()}
    stats=standardization_stats(data[data.split.eq('train')],groups)
    datasets={};loaders={}
    for split in ['train','val','test']:
        ds=IsothermCurveDataset(data[data.split.eq(split)],groups,stats)
        for x in ds.curves:
            row=data.loc[x['row_index'][0]]; info=labelmap.get(tuple(row[k] for k in CURVE_KEYS)) if split=='train' else None
            x['label']=info[0] if info else -1;x['type_train']=info[1] if info else False;x['type_weight']=info[2] if info else 1.
        datasets[split]=ds
        loaders[split]=DataLoader(ds,batch_size=8 if a.smoke else a.batch_size,shuffle=split=='train',num_workers=0 if a.smoke else a.workers,collate_fn=collate)
    cfg={'seed':a.seed,'hidden':32 if a.smoke else 192,'heads':4 if a.smoke else 8,'layers':1 if a.smoke else 2,
         'decoder_layers':1 if a.smoke else 3,'epochs':2 if a.smoke else a.epochs,'batch_size':8 if a.smoke else a.batch_size,
         'types':TYPES,'curve_generator':'fixed_knot_query_independent_v1',
         'fixed_pressure_log10_pa':[-12.0,8.0],'fixed_intervals':160,
         'fixed_reference_log10_pa':6.0,
         'no_early_stop':a.no_early_stop,
         'init_encoder_sha256':sha256(a.init_encoder) if not a.smoke and a.init_encoder and a.init_encoder.exists() else None,
         'freeze_encoder_epochs':a.freeze_encoder_epochs,
         'max_shape_strength':2.0,'calibration_framework_fraction':.15,
         'master_sha256':sha256(HERE/'data/master_11gas.csv.gz'),'labels_sha256':sha256(HERE/'data/reliable_labels_for_transformer.csv'),
         'model_sha256':sha256(HERE/'model.py'),'train_sha256':sha256(HERE/'train.py'),'public_data':False}
    cp=out/'config.json'
    if cp.exists() and json.loads(cp.read_text())!=cfg:raise ValueError('Output configuration differs; use a fresh output directory.')
    if (out/'latest.pt').exists() and not a.resume:raise ValueError('Checkpoint exists. Pass --resume or choose a fresh directory.')
    cp.write_text(json.dumps(cfg,indent=2));labels.to_csv(out/'used_train_labels.csv',index=False)
    data.groupby(['split','framework_type','gas_key']).size().rename('points').to_csv(out/'data_coverage.csv')
    data.groupby(['split','data_origin','gas_key']).size().rename('points').to_csv(out/'data_origin_coverage.csv')
    counts=np.bincount([v[0] for v in labelmap.values() if v[1]],minlength=len(TYPES))
    pd.DataFrame({'type':TYPES,'type_train_curves':counts}).to_csv(out/'label_coverage.csv',index=False)
    model=EquationGuidedTransformer(groups,hidden=cfg['hidden'],heads=cfg['heads'],layers=cfg['layers'],decoder_layers=cfg['decoder_layers'],correction_limit=3.).to(device)
    if not a.resume and not a.smoke and a.init_encoder is not None:
        if not a.init_encoder.exists():raise FileNotFoundError(f'Encoder checkpoint not found: {a.init_encoder}')
        old=torch.load(a.init_encoder,map_location='cpu',weights_only=False)
        if old['groups']!=groups:raise ValueError('Pretrained encoder feature groups differ')
        own=model.state_dict();prefixes=('tokens.','token_type','encoder.')
        selected={k:v for k,v in old['model'].items() if k.startswith(prefixes) and k in own and own[k].shape==v.shape}
        if not selected:raise ValueError('No compatible encoder weights in pretrained checkpoint')
        own.update(selected);model.load_state_dict(own)
        print(f'Loaded {len(selected)} encoder tensors from {a.init_encoder}',flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    best=float('inf');start=0;wait=0;history=[]
    if a.resume:
        ck=torch.load(out/'latest.pt',map_location=device,weights_only=False);model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);start=ck['epoch'];best=ck['best'];wait=ck['wait'];history=ck['history']
        random.setstate(ck['python_rng']);np.random.set_state(ck['numpy_rng']);torch.set_rng_state(ck['torch_rng'].cpu())
        if device.type=='cuda' and ck['cuda_rng'] is not None:torch.cuda.set_rng_state_all([x.cpu() for x in ck['cuda_rng']])
    print(f'device={device}; curves={ {k:len(v) for k,v in datasets.items()} }; labels={counts.tolist()}',flush=True)
    for epoch in range(start,cfg['epochs']):
        encoder_trainable=epoch>=a.freeze_encoder_epochs
        for parameter in model.tokens.parameters():parameter.requires_grad_(encoder_trainable)
        model.token_type.requires_grad_(encoder_trainable)
        for parameter in model.encoder.parameters():parameter.requires_grad_(encoder_trainable)
        model.train();losses=[];t=time.time()
        if not encoder_trainable:
            model.tokens.eval();model.encoder.eval()
        for batch in loaders['train']:
            b=move_batch(batch,device);opt.zero_grad(set_to_none=True);o=model(b);loss,parts=loss_fn(o,b)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();losses.append(float(loss.detach()))
        val=predict(model,loaders['val'],device,data[data.split.eq('val')]);score=val['rmse'];improved=score<best
        if improved:best=score;wait=0
        else:wait+=1
        row={'epoch':epoch+1,'loss':np.mean(losses),'val_rmse':score,'val_mae':val['mae'],'seconds':time.time()-t};history.append(row)
        state={'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch+1,'best':best,'wait':wait,'history':history,'stats':stats,'groups':groups,'config':cfg,'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else None}
        torch.save(state,out/'latest.tmp');os.replace(out/'latest.tmp',out/'latest.pt')
        if improved:torch.save(state,out/'best.pt')
        pd.DataFrame(history).to_csv(out/'history.csv',index=False);print(row,flush=True)
        if not a.no_early_stop and epoch+1>=120 and wait>=60:break
    ck=torch.load(out/'best.pt',map_location=device,weights_only=False);model.load_state_dict(ck['model']);model.eval()
    rawdir=out/'calibration_raw';rawdir.mkdir(exist_ok=True);predict(model,loaders['train'],device,data[data.split.eq('train')],rawdir)
    temperature,thresholds=calibrate(pd.read_csv(rawdir/'curve_types.csv'));(out/'calibration.json').write_text(json.dumps(thresholds,indent=2))
    summary=[]
    grouped=[]
    for split in loaders:
        dest=out/split;dest.mkdir(exist_ok=True)
        split_metrics=predict(model,loaders[split],device,data[data.split.eq(split)],dest,temperature,thresholds)
        summary.append({'split':split,**split_metrics})
        preds=pd.read_csv(dest/'predictions.csv.gz')
        grouped.extend(metric_records(preds,split))
    pd.DataFrame(summary).to_csv(out/'metrics_all_splits.csv',index=False)
    pd.DataFrame(grouped).to_csv(out/'metrics_by_group.csv',index=False)
    experimental_metrics=[]
    for split in loaders:
        predictions=pd.read_csv(out/split/'predictions.csv.gz')
        exp=predictions[predictions.data_origin.eq('nist_experiment')]
        for gas,g in exp.groupby('gas_key'):
            experimental_metrics.append({'split':split,'gas_key':gas,**metrics(g)})
    pd.DataFrame(experimental_metrics,columns=['split','gas_key','n','mae','rmse','r2']).to_csv(
        out/'metrics_nist_experiment_by_gas.csv',index=False)
    diagnostics=[]
    for split in loaders:
        types=pd.read_csv(out/split/'curve_types.csv')
        for kind,count in types.predicted_type.value_counts().items():
            diagnostics.append({'split':split,'type':kind,'curves':int(count),'fraction':count/len(types)})
    pd.DataFrame(diagnostics).to_csv(out/'predicted_type_distribution.csv',index=False)
    correction=[]
    for split in loaders:
        types=pd.read_csv(out/split/'curve_types.csv')
        correction.append({'split':split,'curves':len(types),
                           'shape_strength_mean':float(types.shape_strength.mean()),
                           'shape_strength_p10':float(types.shape_strength.quantile(.1)),
                           'shape_strength_p90':float(types.shape_strength.quantile(.9)),
                           'adjustment_abs_mean':float(pd.concat([types.shape_adjustment_min.abs(),types.shape_adjustment_max.abs()]).mean()),
                           'correction_factor_min':float(types.correction_min.min()),
                           'correction_factor_max':float(types.correction_max.max()),
                           'reported_uncertain_fraction':float((types.reported_type=='uncertain').mean())})
    pd.DataFrame(correction).to_csv(out/'correction_summary.csv',index=False)
    # Deterministic first test batch: interventions diagnose dependence, not physical causality.
    b=move_batch(next(iter(loaders['test'])),device);records=[]
    with torch.no_grad():
        natural=model(b)
        for k in range(len(TYPES)):
            changed=model(b,force_type=k)
            for j,n in enumerate(b['lengths'].tolist()):
                for i in range(n):records.append({'row_index':int(b['row_index'][j,i]),'forced_type':TYPES[k],'natural_type':TYPES[int(natural['selected'][j])],'natural_q':float(natural['pred_log1p'][j,i].expm1()),'forced_q':float(changed['pred_log1p'][j,i].expm1())})
    pd.DataFrame(records).merge(data[CURVE_KEYS+['pressure_Pa']].rename_axis('row_index').reset_index(),on='row_index').to_csv(out/'type_interventions.csv',index=False)
    masks=[]
    with torch.no_grad():
        for group in groups:
            changed=model(b,mask_group=group);v=b['mask']
            masks.append({'group':group,'curves':len(b['lengths']),'type_change_fraction':float((changed['selected']!=natural['selected']).float().mean()),'mean_abs_uptake_change':float((changed['pred_log1p'].expm1()-natural['pred_log1p'].expm1()).abs()[v].mean())})
    pd.DataFrame(masks).to_csv(out/'group_masking_diagnostic.csv',index=False)
    (out/'COMPLETE.txt').write_text('SMOKE ONLY' if a.smoke else 'Seed 42 completed; best checkpoint selected by validation RMSE.')
    print(pd.DataFrame(summary).to_string(index=False),flush=True)
if __name__=='__main__':main()
