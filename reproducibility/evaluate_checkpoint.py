"""Re-evaluate the frozen paper checkpoint against the unchanged test split."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from prepared_data import load_master,sha256
from legacy_components import IsothermCurveDataset
from model import EquationGuidedTransformer
from train import collate,predict,metrics
HERE=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--output',type=Path,default=HERE/'outputs/evaluation');a=p.parse_args()
    torch.set_num_threads(4)
    ck=torch.load(HERE/'reference_run/best.pt',map_location='cpu',weights_only=False);cfg=ck['config']
    assert cfg['master_sha256']==sha256(HERE/'data/master_11gas.csv.gz')
    assert cfg['model_sha256']==sha256(HERE/'model.py')
    data,groups=load_master(HERE/'data/master_11gas.csv.gz');data=data[data.split.eq('test')].copy()
    if a.smoke:data=data[data.framework_id.isin(data.framework_id.unique()[:3])].copy()
    ds=IsothermCurveDataset(data,groups,ck['stats'])
    for c in ds.curves:c.update(label=-1,type_train=False,type_weight=1.)
    loader=DataLoader(ds,batch_size=64,shuffle=False,collate_fn=collate)
    model=EquationGuidedTransformer(groups,hidden=cfg['hidden'],heads=cfg['heads'],layers=cfg['layers'],decoder_layers=cfg['decoder_layers'])
    model.load_state_dict(ck['model']);a.output.mkdir(parents=True,exist_ok=True)
    result=predict(model,loader,torch.device('cpu'),data,out=a.output)
    current=pd.read_csv(a.output/'predictions.csv.gz')
    reported=current[~current.data_origin.eq('self_experiment')]
    report=dict(smoke=a.smoke,all_test=result,excluding_self_experiment=metrics(reported))
    (a.output/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
