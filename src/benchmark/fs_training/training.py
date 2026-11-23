"""FS-specific annotation-aware training, validation selection and native metrics."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from tools.common_segmentation_data import CommonPatchDataset, EpochDrawSampler, _seed, random_low_resolution_xy
from tools.common_segmentation_inference import infer_volume
from tools.common_segmentation_models import build_model as reference_model
from tools.lossless_slab_cache import SlabCase
from tools.native_grid_metrics import MODALITIES, native_grid_scores
from tools.native_reference_pack import atomic_json, file_sha256, read_reference_case


def validate_gpu_pool(pool, physical):
    if not 1 <= len(pool) <= 2 or len(set(pool)) != len(pool) or physical not in pool:
        raise ValueError('FS permits at most two distinct physical GPUs and requires pool membership')


def masked_loss(logits, labels, valid):
    if logits.shape != labels.shape or logits.shape != valid.shape or logits.shape[1] not in (1,3):
        raise ValueError('matching one-task or three-modality logits, labels and annotation coverage required')
    if not torch.isfinite(logits).all() or not torch.all((labels==0)|(labels==1)) or not torch.all((valid==0)|(valid==1)):
        raise ValueError('invalid loss inputs')
    if torch.any((labels != 0) & (valid == 0)):
        raise ValueError('foreground outside annotated domain')
    logits, labels, valid = logits.float(), labels.float(), valid.float()
    axes = (2,3,4)
    count = valid.sum(axes)
    present = count > 0
    if not present.any():
        raise ValueError('patch contains no annotated voxels')
    probabilities = logits.sigmoid()*valid
    dice = (2*(probabilities*labels).sum(axes)+1e-5)/(probabilities.sum(axes)+(labels*valid).sum(axes)+1e-5)
    bce = (F.binary_cross_entropy_with_logits(logits, labels, reduction='none')*valid).sum(axes)/count.clamp_min(1)
    return (.5*bce[present] + .5*(1-dice[present])).mean()


class FSPatches(Dataset):
    def __init__(self, rows, roi, seed, fingerprint):
        self.base = CommonPatchDataset(rows, roi, seed, fingerprint, augment=False)
        self.roi, self.seed = tuple(roi), seed

    def __len__(self):
        return len(self.base)

    def __getitem__(self, token):
        item = self.base[token]
        epoch, draw, index = token
        path = Path(self.base.rows[index]['common_cache_path'])/'annotation_coverage.npz'
        with np.load(path) as f:
            valid = torch.from_numpy(f['valid'].copy())
        pad = tuple(v for n,w in reversed(list(zip(valid.shape[1:],self.roi))) for v in (0,max(0,w-n)))
        if any(pad):valid = F.pad(valid,pad)
        slices = tuple(slice(int(s),int(s)+w) for s,w in zip(item['crop_starts'],self.roi))
        valid = valid[(slice(None),*slices)].float().contiguous()
        image, label = item['image'], item['label']
        generator = torch.Generator().manual_seed(_seed(self.seed,epoch,draw,'FS_augmentation'))
        for axis in (1,2,3):
            if torch.rand((),generator=generator)<.5:
                image,label,valid = [torch.flip(v,(axis,)) for v in (image,label,valid)]
        for c in range(3):
            support = image[c]!=0
            scale = .9+.2*torch.rand((),generator=generator)
            shift = -.1+.2*torch.rand((),generator=generator)
            noise = .02*torch.randn(image[c].shape,generator=generator)
            image[c] = torch.where(support,image[c]*scale+shift+noise,image[c])
        item.update(image=random_low_resolution_xy(image,generator,.25),label=label,valid=valid)
        return item


def make_model(name, roi):
    if name=='dynunet':
        return reference_model('reference_dynunet')
    from benchmark.fair_training.models import build_model
    return build_model(name,roi)


def atomic_checkpoint(path, payload):
    temporary = Path(str(path)+'.partial')
    torch.save(payload,temporary)
    os.replace(temporary,path)


@torch.inference_mode()
def evaluate(model, rows, inputs, roi, hd95, output, split, precision='bf16'):
    records=[]
    for index,row in enumerate(rows):
        reader=SlabCase(row['common_cache_path'])
        case_seed=int.from_bytes(hashlib.sha256(f"20261116:FS_inference:{row['sample_id']}".encode()).digest()[:8],'little')%(2**63)
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(case_seed);torch.cuda.manual_seed_all(case_seed)
            logits=infer_volume(model,torch.from_numpy(reader.read('image')),roi,'cuda:0',precision)
        labels,affines,_=read_reference_case(inputs/'native_references',row['sample_id'])
        scores=native_grid_scores(logits.numpy(),np.array(reader.metadata['affine']),labels,affines,include_hd95=hd95)
        records.append(dict(sample_id=row['sample_id'],split=split,**scores))
        atomic_json(output/'evaluation_progress.json',dict(split=split,completed=index+1,total=len(rows),include_hd95=hd95))
        if (index+1)%5==0 or index+1==len(rows):
            print(json.dumps(dict(evaluating=split,completed=index+1,total=len(rows))),flush=True)
    if {r['sample_id'] for r in records}!={r['sample_id'] for r in rows} or len(records)!=len(rows):
        raise ValueError('evaluation case coverage mismatch')
    return records


def export(records, directory, split, checkpoint_sha):
    import pandas as pd
    directory.mkdir(parents=True,exist_ok=True)
    frame=pd.DataFrame(records).sort_values(['mean_dice','sample_id'])
    frame.to_csv(directory/f'{split}_per_sample.csv',index=False)
    frame.to_excel(directory/f'{split}_per_sample.xlsx',index=False)
    result=dict(n=len(records),mean_dice=float(frame.mean_dice.mean()),checkpoint_sha256=checkpoint_sha,modalities={})
    for mod in MODALITIES:
        hd=frame[f'hd95_mm_{mod}']
        result['modalities'][mod]=dict(dice=float(frame[f'dice_{mod}'].mean()),hd95_mm=float(hd.mean()) if hd.notna().any() else None,
            hd95_valid=int(hd.notna().sum()),hd95_undefined=int(hd.isna().sum()),
            empty_predictions=int((frame[f'predicted_voxels_{mod}']==0).sum()))
    hd_columns=[f'hd95_mm_{mod}' for mod in MODALITIES]
    complete=frame[hd_columns].notna().all(axis=1)
    result.update(macro_hd95_mm=float(frame.loc[complete,hd_columns].mean(axis=1).mean()) if complete.any() else None,
                  macro_hd95_valid=int(complete.sum()),macro_hd95_undefined=int((~complete).sum()))
    atomic_json(directory/f'{split}_metrics.json',result)
    return result


def train(config, inputs, output):
    inputs,output=Path(inputs),Path(output)
    if (output/'completed.json').exists():
        raise FileExistsError('completed FS run preserved')
    manifest_path=inputs/'manifest.json'
    prepared=json.loads((inputs/'prepared.json').read_text())
    if file_sha256(manifest_path)!=prepared['manifest_sha256']:
        raise ValueError('prepared FS manifest changed')
    from src.data import read_dataset
    data=read_dataset('foshan')
    smoke=bool(config.get('_smoke'))
    output.mkdir(parents=True,exist_ok=True)
    config_sha=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    frozen=output/'run_config.json'
    if frozen.exists() and json.loads(frozen.read_text())['config_sha256']!=config_sha:
        raise ValueError('resume config differs')
    if not frozen.exists():
        atomic_json(frozen,dict(config=config,config_sha256=config_sha,manifest_sha256=prepared['manifest_sha256'],
            cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],source_sha256=file_sha256(__file__),
            split_counts=prepared['split_counts'],start_time=time.time()))
    elif json.loads(frozen.read_text())['source_sha256']!=file_sha256(__file__):
        raise ValueError('training implementation changed while run was active')
    seed=config['seed'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.cuda.set_device(0);torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    roi=tuple(config['roi_xyz'])
    from .runtimes import build_runtime
    runtime=build_runtime(config,data,output)
    model=runtime.model;optimizer=runtime.optimizer;scheduler=runtime.scheduler
    updates=math.ceil(len(data['splits']['train'])/config['effective_batch'])
    dataset=FSPatches((data['splits']['train'][:4] if smoke else data['splits']['train']),roi,seed,data['preprocessing_fingerprint'])
    sampler=EpochDrawSampler(len(dataset),seed,effective_global_batch=config['effective_batch'])
    loader=DataLoader(dataset,batch_size=1,sampler=sampler,num_workers=1,pin_memory=True,persistent_workers=True)
    start_epoch=0;best=-float('inf');anchor=-float('inf');wait=0;step=0
    latest=output/'last.pt'
    if latest.exists():
        saved=torch.load(latest,map_location='cpu',weights_only=False)
        if saved['config_sha256']!=config_sha:raise ValueError('checkpoint config mismatch')
        model.load_state_dict(saved['state_dict']);optimizer.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler'])
        start_epoch=saved['epoch'];best=saved['best'];anchor=saved['anchor'];wait=saved['wait'];step=saved['step']
        torch.set_rng_state(saved['cpu_rng']);torch.cuda.set_rng_state(saved['cuda_rng'])
        np.random.set_state(saved['numpy_rng']);random.setstate(saved['python_rng'])
    finished_path=output/'training_finished.json'
    end_epoch=start_epoch if finished_path.exists() else (1 if smoke else config['max_epochs'])
    for epoch in range(start_epoch,end_epoch):
        runtime.before_epoch(epoch)
        optimizer,scheduler=runtime.optimizer,runtime.scheduler
        sampler.set_epoch(epoch);model.train();optimizer.zero_grad(set_to_none=True)
        loss_sum=0.;draws=0
        for batch in loader:
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=config.get('precision','bf16')=='bf16'):
                loss=runtime.loss(batch['image'].cuda(non_blocking=True),batch['label'].cuda(non_blocking=True),batch['valid'].cuda(non_blocking=True))
            (loss/config['effective_batch']).backward()
            draws+=1;loss_sum+=float(loss.detach())
            if draws%config['effective_batch']==0:
                if runtime.clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(),runtime.clip_norm,error_if_nonfinite=True)
                elif any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                    raise ValueError('nonfinite unscaled gradients')
                optimizer.step();optimizer.zero_grad(set_to_none=True);runtime.after_update();step+=1
                if step==1 or step%25==0:
                    print(json.dumps(dict(epoch=epoch+1,step=step,loss=float(loss.detach()),gpu_memory_gb=torch.cuda.max_memory_allocated()/1024**3)),flush=True)
        row=dict(epoch=epoch+1,step=step,train_patch_loss=loss_sum/draws,validation_mean_dice=None,best_val=None,wait=wait)
        if smoke or (epoch+1)%config['validate_every']==0 or epoch+1==config['max_epochs']:
            records=evaluate(model,(data['splits']['val'][:1] if smoke else data['splits']['val']),inputs,roi,False,output,'val',config.get('precision','bf16'))
            score=float(np.mean([r['mean_dice'] for r in records]));save=score>best
            if save:best=score
            if score>anchor+config['min_delta']:anchor=score;wait=0
            else:wait+=1
            row.update(validation_mean_dice=score,best_val=best,wait=wait)
            if save:
                atomic_checkpoint(output/'best.pt',dict(state_dict=model.state_dict(),epoch=epoch+1,step=step,
                    val_mean_dice=score,config_sha256=config_sha,manifest_sha256=prepared['manifest_sha256']))
            atomic_json(output/f'val_epoch_{epoch+1:03d}.json',dict(score=score,records=records))
        atomic_checkpoint(latest,dict(state_dict=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
            epoch=epoch+1,best=best,anchor=anchor,wait=wait,step=step,config_sha256=config_sha,
            cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate()))
        curve=output/'training_curve.csv';exists=curve.exists()
        with curve.open('a') as f:
            writer=csv.DictWriter(f,fieldnames=list(row))
            if not exists:writer.writeheader()
            writer.writerow(row)
        print(json.dumps(row),flush=True)
        if epoch+1>=config['min_epochs'] and wait>=config['patience']:
            print(json.dumps(dict(early_stop=True,epoch=epoch+1,best_val=best)),flush=True)
            break
    if not finished_path.exists():
        atomic_json(finished_path,dict(final_epoch=epoch+1,step=step,best_val=best,
            early_stopped=epoch+1<config['max_epochs']))
    saved=torch.load(output/'best.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(saved['state_dict']);checkpoint_sha=file_sha256(output/'best.pt')
    metrics={}
    for split in (('val',) if smoke else ('val','test','train')):
        records=evaluate(model,(data['splits'][split][:1] if smoke else data['splits'][split]),inputs,roi,True,output,split,config.get('precision','bf16'))
        metrics[split]=export(records,output/'final',split,checkpoint_sha)
        print(json.dumps(dict(final_split=split,**metrics[split])),flush=True)
    atomic_json(output/'completed.json',dict(metrics=metrics,selected_epoch=saved['epoch'],
        checkpoint_sha256=checkpoint_sha,manifest_sha256=prepared['manifest_sha256'],same_checkpoint_all_splits=True))


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--inputs',required=True);p.add_argument('--output',required=True)
    args=p.parse_args();config=json.loads(Path(args.config).read_text())
    physical=int(os.environ['CUDA_VISIBLE_DEVICES'])
    validate_gpu_pool(config['allowed_gpu_pool'],physical)
    lock=open(f'/tmp/fs_segmentation_gpu_{physical}.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    train(config,args.inputs,args.output)


if __name__=='__main__':main()
