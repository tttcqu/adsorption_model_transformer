from pathlib import Path
import json
import pandas as pd
from prepared_data import load_master

root=Path(__file__).resolve().parent
d,groups=load_master(root/'data/master_11gas.csv.gz')
own=d[d.data_origin.eq('self_experiment')]
train=own[own.split.eq('train')];test=own[own.split.eq('test')]
assert len(train)==46 and train.nist_material_name.eq('UiO-66').all() and train.gas_key.eq('Ar').all()
assert len(test)==153 and own.split.ne('val').all()
assert own[own.nist_material_name.eq('MgMOF-74')].split.eq('test').all()
assert own[own.nist_material_name.eq('UiO-66') & own.gas_key.eq('N2')].split.eq('test').all()
assert not own.evaluation_role.eq('train_anchor').any()
e=pd.read_csv(root/'data/self_experiment_all_200_points.csv')
assert e.evaluation_role.eq('test').sum()==154 and e.evaluation_role.eq('train_curve').sum()==46
a=json.loads((root/'data/strict_split_audit.json').read_text())
ids=set(a['matched_framework_ids']['ZIF-8'])
assert d[d.original_framework_id.isin(ids)&d.gas_key.eq('propane')].split.eq('test').all()
labels=pd.read_csv(root/'data/reliable_labels_for_transformer.csv')
assert not labels.framework_id.str.startswith('selfexp:').any()
assert 'a.init_encoder=None;a.freeze_encoder_epochs=0' in (root/'train.py').read_text()
print('PASS dataset: UiO-66 Ar 46 training points; all other 154 self-experiment points test (including one analytical zero); UiO-66 N2 remains test; ZIF-8 propane holdout preserved.')

# Original NIST Ar holdouts must have no training-only teacher labels.
ar=d[d.data_origin.eq('nist_experiment') & d.gas_key.eq('Ar')]
assert ar.groupby('split').size().to_dict()=={'test':77,'train':353,'val':74}
hold=ar[ar.split.ne('train')]
assert hold.teacher_shape.isna().all() and hold.teacher_reliability.isna().all()
assert not labels.framework_id.isin(hold.framework_id).any()
assert ar.groupby('framework_id').split.nunique().eq(1).all()
print('PASS NIST Ar: train 353 / val 74 / test 77; complete groups held out, training labels removed.')
