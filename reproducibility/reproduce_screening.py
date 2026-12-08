"""Compute H2 capacities for an explicitly supplied candidate input table."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import torch
from model import EquationGuidedTransformer
HERE=Path(__file__).resolve().parent
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True,help='Candidate CSV with every model feature, gas descriptors and temperature');ap.add_argument('--limit',type=int);a=ap.parse_args()
    torch.set_num_threads(4)
    ck=torch.load(HERE/'reference_run/best.pt',map_location='cpu',weights_only=False);c=ck['config']
    d=pd.read_csv(a.input)
    if d.empty:raise ValueError('No candidate rows')
    if a.limit:d=d.head(a.limit)
    m=EquationGuidedTransformer(ck['groups'],hidden=c['hidden'],heads=c['heads'],layers=c['layers'],decoder_layers=c['decoder_layers']);m.load_state_dict(ck['model']);m.eval()
    pressures=np.array([1.,5.,100.]);pred=[]
    with torch.inference_mode():
        for start in range(0,len(d),64):
            sub=d.iloc[start:start+64];b={}
            for group,cols in ck['groups'].items():
                mu,sd=ck['stats'][group];b[group]=torch.tensor((sub[cols].to_numpy(np.float32)-mu)/sd,dtype=torch.float32)
            b['pressure']=torch.tensor(np.tile(np.log10(pressures*1e5),(len(sub),1)),dtype=torch.float32);b['mask']=torch.ones_like(b['pressure'],dtype=torch.bool)
            pred.append(m(b)['pred_log1p'].expm1().numpy())
    q=np.concatenate(pred);out=d[['framework_id','framework_type']].copy()
    for i,p in enumerate(pressures):out[f'q_{p:g}bar_molkg']=q[:,i]
    out['working_capacity_molkg']=q[:,2]-q[:,1]
    out['rank']=out.groupby('framework_type').working_capacity_molkg.rank(method='first',ascending=False).astype(int)
    dest=HERE/'outputs/screening';dest.mkdir(parents=True,exist_ok=True);out.to_csv(dest/'recomputed_rankings.csv',index=False)
    print('Saved',len(out),'candidates to',dest)
if __name__=='__main__':main()
