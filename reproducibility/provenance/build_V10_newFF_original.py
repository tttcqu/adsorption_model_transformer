from pathlib import Path
import shutil,json,hashlib
import pandas as pd,numpy as np
root=Path.cwd();src=root/'grid_independent_isotherm_50_100bar_nistclean_v4_server_xin_V10';dst=root/'grid_independent_isotherm_50_100bar_nistclean_v4_server_xin_V10_newFF'
if dst.exists():raise RuntimeError('Destination already exists')
dst.mkdir();shutil.copytree(src/'data',dst/'data')
for f in src.iterdir():
 if f.is_file() and f.suffix in ['.py','.txt','.sh']:shutil.copy2(f,dst/f.name)
d=pd.read_csv(src/'data/master_11gas.csv.gz',low_memory=False);original=d.copy();mapping=pd.read_csv(root/'grid_independent_isotherm_50_100bar_10gas_server/data/high_pressure_structure_mapping_audit.csv').drop_duplicates('original_cif_name').set_index('original_cif_name').framework_id
cases=[('cof','H2','single/cof/hydrogen_xin_cof_summary.csv'),('mof','H2','single/mof/hydrogen_xin_summary.csv'),('mof','O2','single/mof/oxygen_xin_summary.csv'),('mof','N2','single/mof/nitrogen_xin_summary.csv')];affected=[];audit=[]
keys=['framework_id','gas_key','temperature_K','pressure_Pa']
for typ,gas,file in cases:
 n=pd.read_csv(file);material=n.file.str.extract(r'(?:^|/)\d+(?:\.\d+)?K/([^/]+)')[0];n['framework_id']=material.map(mapping) if typ=='mof' else 'cof:'+material;n['gas_key']=gas;n=n.rename(columns={'temperature':'temperature_K','pressure':'pressure_Pa'})
 assert not n.duplicated(keys).any();lookup=n.set_index(keys).abs_loading_molkg
 mask=d.framework_type.eq(typ)&d.gas_key.eq(gas)&d.data_origin.str.startswith('raspa_simulation');ix=d.index[mask];values=lookup.reindex(pd.MultiIndex.from_frame(d.loc[ix,keys]));ok=values.notna().to_numpy();matched=ix[ok];assert len(matched)==len(ix),(gas,'missing old points',len(ix)-len(matched))
 old=d.loc[matched,'abs_loading_molkg'].to_numpy();new=values.to_numpy()[ok];assert np.isfinite(new).all() and (new>=0).all();d.loc[matched,'abs_loading_molkg']=new;affected.extend(matched)
 audit.append(dict(type=typ,gas=gas,new_rows=len(n),replaced_rows=len(matched),extra_new_rows=len(n)-len(matched),source=file,sha256=hashlib.sha256(Path(file).read_bytes()).hexdigest()))
changedkeys=d.loc[affected,keys[:3]].drop_duplicates();labels=pd.read_csv(dst/'data/reliable_labels_for_transformer.csv');marked=labels.merge(changedkeys.assign(replaced=True),on=keys[:3],how='left');removed=marked[marked.replaced.eq(True)].drop(columns='replaced');removed.to_csv(dst/'data/removed_stale_equation_labels.csv',index=False);marked[~marked.replaced.eq(True)].drop(columns='replaced').to_csv(dst/'data/reliable_labels_for_transformer.csv',index=False)
d.loc[affected,['teacher_shape','teacher_reliability']]=np.nan;d.loc[affected,'shape_prior_at_p']=0.;d.loc[affected,'shape_prior_label']=-1;d['target_log1p_q']=np.log1p(d.abs_loading_molkg)
assert d[keys+['split']].equals(original[keys+['split']]);d.to_csv(dst/'data/master_11gas.csv.gz',index=False)
m=json.loads((dst/'data/manifest.json').read_text());m['master_sha256']=hashlib.sha256((dst/'data/master_11gas.csv.gz').read_bytes()).hexdigest();(dst/'data/manifest.json').write_text(json.dumps(m,indent=2))
report=dict(replacements=audit,total_rows=len(d),split=d.groupby('split').size().to_dict(),removed_stale_labels=len(removed),seed=242,epochs=200,base='V10',policy='Replace existing simulation targets only; preserve all identities and splits; remove affected stale equation labels; no warm start')
(dst/'replacement_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
(dst/'run_train_newFF_seed242.sh').write_text('#!/usr/bin/env bash\nset -euo pipefail\ncd "$(dirname "$0")"\npython verify_v10.py\npython -u train.py --seed 242 --epochs 200 --batch-size 64 --workers 4 --threads 4 --output-dir outputs_newFF_seed242\npython evaluate_self_experiment.py --checkpoint outputs_newFF_seed242/best.pt\n',newline='\n')
