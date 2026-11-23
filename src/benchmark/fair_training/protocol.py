"""Immutable cohort guards, restartable selection and native metric exports."""
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

from src.paths import HSL as ROOT, BENCHMARK as SOURCE_ROOT, GCNC_MANIFEST as MANIFEST
from src.paths import GCNC_CACHE as CACHE, GCNC_REFERENCE as REFERENCE
MANIFEST_SHA='427afdbf25a0d193c129e029d771d2ad042876de4951c68041956be08482cdf8'
FINGERPRINT='4c27b03e530606f798c191fefc5218959a80c3025eac506acaa5a9ad1281f2c9'
RESULTS=ROOT/'results/fair_benchmark_20261110'


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def atomic_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.'+path.name,dir=path.parent)
    try:
        with os.fdopen(fd,'w') as f:
            json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


def validate_manifest(data,require_counts=True):
    if data['modalities']!=['T1','T1+C','T2'] or set(data['splits'])!={'train','val','test'}:raise ValueError('modality/split contract')
    patients=set();groups={}
    for split,rows in data['splits'].items():
        for row in rows:
            if row['sample_id'] in patients:raise ValueError('duplicate patient identity')
            patients.add(row['sample_id'])
            if row['split']!=split:raise ValueError('row split mismatch')
            groups.setdefault(row['image_group'],set()).add(split)
    if any(len(s)>1 for s in groups.values()):raise ValueError('image group leakage across splits')
    if require_counts and {s:len(r) for s,r in data['splits'].items()}!={'train':636,'val':269,'test':166}:raise ValueError('fixed cohort counts changed')


def assert_process_envelope(workers=2):
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if len(visible) != 1 or not visible[0] or not 0 <= workers <= 2:
        raise ValueError('Baseline training expects one visible GPU and at most two loader workers.')


class SelectionState:
    def __init__(self,patience=4,min_delta=.001,min_epochs=20):
        self.patience=patience;self.min_delta=min_delta;self.min_epochs=min_epochs
        self.raw_best=None;self.anchor=None;self.wait=0
    def observe(self,score,epoch):
        if not math.isfinite(score):raise ValueError('nonfinite validation score')
        save=self.raw_best is None or score>self.raw_best
        if save:self.raw_best=score
        if self.anchor is None or score-self.anchor>=self.min_delta:self.anchor=score;self.wait=0
        else:self.wait+=1
        return dict(save_best=save,stop=epoch>=self.min_epochs and self.wait>=self.patience)
    def state_dict(self):return vars(self).copy()
    def load_state_dict(self,state):self.__dict__.update(state)


def training_is_frozen(output,selection=None,epoch=0):
    """Once test becomes accessible, every restart can only score selected weights."""
    return (Path(output).joinpath('frozen.json').exists()
            or (selection is not None and epoch>=selection.min_epochs and selection.wait>=selection.patience))


def load_data():
    if sha256(MANIFEST)!=MANIFEST_SHA:raise ValueError('immutable manifest checksum changed')
    data=json.loads(MANIFEST.read_text());validate_manifest(data)
    receipt=Path(os.environ.get('SEQCOSEG_GCNC_AUDIT', ROOT/'results/common_coherence_fullbudget_v2_20261107/reference_dynunet/run_config.json'))
    prior=json.loads(receipt.read_text())
    if prior['common_protocol']['cohort_sha256']!=MANIFEST_SHA or prior['preprocessing_fingerprint']!=FINGERPRINT:raise ValueError('prior audited input receipt differs')
    cache_root=Path(os.environ.get('HSL_LOCAL_CACHE_ROOT', str(CACHE)))
    reference_root=Path(os.environ.get('HSL_LOCAL_REFERENCE_ROOT', str(REFERENCE)))
    metadata_hashes={};historical_reference_split_differences=[]
    for split,rows in data['splits'].items():
        for row in rows:
            case=cache_root/'cases'/row['sample_id'];meta=json.loads((case/'metadata.json').read_text())
            if meta['provenance']['sample_id']!=row['sample_id'] or meta['provenance']['protocol_fingerprint']!=FINGERPRINT:raise ValueError('cache identity/fingerprint changed')
            if meta['provenance']['protocol']['modalities']!=data['modalities']:raise ValueError('modality order changed')
            reference=reference_root/row['sample_id']/'metadata.json'
            if sha256(reference)!=(reference.parent/'metadata.sha256').read_text().strip():raise ValueError('native reference metadata changed')
            native=json.loads(reference.read_text())
            if native['center']!=row['center'] or native['sample_id']!=row['sample_id']:raise ValueError('native reference identity changed')
            if native['split']!=split:historical_reference_split_differences.append(dict(sample_id=row['sample_id'],native_historical_split=native['split'],authoritative_manifest_split=split))
            if any(native['modalities'][m]['source_path']!=row['source_masks'][m] for m in data['modalities']):raise ValueError('native mask provenance changed')
            row.update(common_cache_path=str(case),common_input_shape=meta['shape'],common_input_affine=meta['affine'])
            metadata_hashes[row['sample_id']]=sha256(case/'metadata.json')
    data.update(preprocessing_fingerprint=FINGERPRINT,reference_root=str(reference_root),
                split_counts={s:len(r) for s,r in data['splits'].items()},
                input_audit_receipt=dict(path=str(receipt),sha256=sha256(receipt),
                reuse='Prior full source/cache/native audit; immutable current cohort plus1071 metadata identities/fingerprints checked. Encoded chunks and native files checked each read.',cache_metadata_sha256=metadata_hashes,historical_reference_split_differences=historical_reference_split_differences))
    return data


def export_metrics(records,split,folder,checkpoint_sha=None):
    import numpy as np
    import pandas as pd
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    frame=pd.DataFrame(records).sort_values('sample_id')
    if frame.sample_id.duplicated().any() or not np.isfinite(frame.mean_dice).all():raise ValueError('invalid patient metric aggregation')
    for original,alias in [('sample_id','patient_id'),('dice_T1','T1Dice'),('dice_T1+C','T1cDice'),('dice_T2','T2Dice'),('mean_dice','meanDice')]:
        if original in frame:frame[alias]=frame[original]
    frame.to_csv(folder/f'{split}_per_patient_dice.csv',index=False)
    frame.to_excel(folder/f'{split}_per_patient_dice.xlsx',index=False)
    centers=[]
    def stats(p):return dict(n=len(p),mean_dice=float(p.mean_dice.mean()),median_dice=float(p.mean_dice.median()),std_dice=float(p.mean_dice.std(ddof=0)))
    for center,p in frame.groupby('center'):centers.append(dict(center=int(center),**stats(p)))
    pd.DataFrame(centers).to_csv(folder/f'{split}_centers.csv',index=False)
    result=dict(split=split,**stats(frame),centers=centers,score_space='native_label_grid',
                patient_ids=frame.sample_id.tolist(),checkpoint_sha256=checkpoint_sha,
                inference_seconds=float(frame.get('inference_seconds',pd.Series([0])).sum()),
                empty_mask_convention='both empty Dice1; native_grid_metrics EPS1e-8; equal patient and modality weights')
    result['modalities']={m:dict(mean=float(frame[f'dice_{m}'].mean()),median=float(frame[f'dice_{m}'].median()),std=float(frame[f'dice_{m}'].std(ddof=0))) for m in ('T1','T1+C','T2') if f'dice_{m}' in frame}
    atomic_json(folder/f'{split}_metrics.json',result);return result
