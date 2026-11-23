"""Restartable common-budget learning and validation-only model selection."""
import argparse
import csv
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import time
import traceback

import numpy as np
import torch
from torch.utils.data import DataLoader
from tools.common_segmentation_data import CommonPatchDataset,EpochDrawSampler
from tools.common_segmentation_training import segmentation_loss
from tools.common_segmentation_inference import evaluate_case
from .protocol import (load_data,SelectionState,assert_process_envelope,atomic_json,
                       sha256,export_metrics,REFERENCE,MANIFEST_SHA,FINGERPRINT,training_is_frozen)
from .models import build_model
from .validation_cadence import consecutive_small_gain_checks, should_validate, validation_interval


def checkpoint(path,payload):
    tmp=Path(str(path)+'.partial');torch.save(payload,tmp);os.replace(tmp,path)


def append_csv(path,row):
    exists=path.exists()
    with path.open('a') as f:
        writer=csv.DictWriter(f,fieldnames=list(row))
        if not exists:writer.writeheader()
        writer.writerow(row)


def evaluate(model,rows,reference_root,roi,precision,out,split):
    records=[]
    physical_eval_gpus=[int(value) for value in os.environ.get('HSL_PARALLEL_EVAL_GPU_IDS','').split(',') if value.strip()]
    if physical_eval_gpus:
        if precision!='float32':raise ValueError('Parallel evaluation currently requires FP32')
        from .parallel_evaluation import evaluate_parallel
        config_path=Path(out)/'requested_config.json'
        if not config_path.is_file():config_path=Path(out)/'run_config.json'
        config=json.loads(config_path.read_text())
        try:
            return evaluate_parallel(model,rows,reference_root,roi,out,split,
                physical_eval_gpus,os.environ['CUDA_VISIBLE_DEVICES'],config)
        except Exception as exc:
            atomic_json(Path(out)/'evaluation_failure.json',dict(split=split,error=repr(exc),completed=0,total=len(rows),parallel=True))
            raise
    for i,row in enumerate(rows):
        start=time.monotonic()
        try:
            # Diffusion sampling has random initial noise. Freeze that noise per
            # patient across validations/restarts, independently of training RNG.
            case_seed=int.from_bytes(hashlib.sha256(f"20261104:inference:{row['sample_id']}".encode()).digest()[:8],'little')%(2**63)
            with torch.random.fork_rng(devices=[0]):
                torch.manual_seed(case_seed);torch.cuda.manual_seed_all(case_seed)
            record=evaluate_case(model,row,reference_root,roi,'cuda:0',FINGERPRINT,precision)
        except Exception as exc:
            atomic_json(out/'evaluation_failure.json',dict(sample_id=row['sample_id'],split=split,error=repr(exc),completed=len(records),total=len(rows)))
            raise
        record['inference_seconds']=time.monotonic()-start;records.append(record)
        if (i+1)%10==0 or i+1==len(rows):
            atomic_json(out/'evaluation_progress.json',dict(split=split,completed=i+1,total=len(rows)))
            print(json.dumps(dict(evaluating=split,completed=i+1,total=len(rows))),flush=True)
    if len(records)!=len(rows) or {r['sample_id'] for r in records}!={r['sample_id'] for r in rows}:raise ValueError('evaluation coverage mismatch')
    return records


def run(config,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    assert_process_envelope(config['workers'])
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    seed=config['seed'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.cuda.set_device(0);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False
    smoke=bool(config.get('_smoke'))
    data=load_data();atomic_json(out/'input_audit.json',data['input_audit_receipt'])
    atomic_json(out/'split_ids.json',{s:[r['sample_id'] for r in rows] for s,rows in data['splits'].items()})
    roi=tuple(config['roi_xyz']);name=config['model'];precision=config['precision'];runtime=None
    max_epochs=1 if config.get('_smoke') else int(config.get('max_epochs',120))
    validation_every=1 if smoke else int(config.get('validation_every_epochs',config.get('validate_every_epochs',5)))
    early_stopping=bool(config.get('early_stopping',True))
    if max_epochs<1 or validation_every<1 or max_epochs%validation_every:
        raise ValueError('training must end on a scheduled validation epoch')
    if name=='mars_joint_decoder':
        from .joint_runtime import build_joint_runtime,verify_spacing
        atomic_json(out/'spacing_audit.json',verify_spacing(data['splits'],config['spacing_xyz']))
        runtime=build_joint_runtime(config,'cuda:0',out)
        model=runtime.model;optimizer=runtime.optimizer;scheduler=runtime.scheduler
    elif name in ('nnunet_resenc_l','mars_b','mars_b_lged','mars_b_physics','mars_b_multiscale','mars_b_geometry','primus_m'):
        from .official import build_official
        runtime=build_official(name,roi,'cuda:0',out,train_amp=config.get('train_amp',True))
        model=runtime.model;optimizer=runtime.optimizer;scheduler=runtime.scheduler
    elif name=='sam_med3d_turbo':
        from .special import build_sam_runtime
        runtime=build_sam_runtime(roi,'cuda:0',out)
        model=runtime.model;optimizer=runtime.optimizer;scheduler=runtime.scheduler
    else:
        model=build_model(name,roi).cuda()
        if config.get('optimizer')=='SGD':
            optimizer=torch.optim.SGD(model.parameters(),lr=config['lr'],weight_decay=config['weight_decay'],momentum=.99,nesterov=True)
        else:optimizer=torch.optim.AdamW(model.parameters(),lr=config['lr'],weight_decay=config['weight_decay'])
        if config.get('scheduler')=='poly':
            scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda n:(1-min(n,120*159)/(120*159))**.9)
        elif config.get('warmup_epochs'):
            warm=config['warmup_epochs']*159
            scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda n:min((n+1)/warm,1.)*.5*(1+np.cos(np.pi*max(0,n-warm)/(120*159-warm))))
        else:scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=120*159)
    parameters=[p for p in model.parameters() if p.requires_grad]
    reference_root=Path(data['reference_root'])
    config_sha=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    frozen=out/'run_config.json'
    if frozen.exists() and json.loads(frozen.read_text())['config_sha256']!=config_sha:raise ValueError('resume config changed')
    if not frozen.exists():atomic_json(frozen,dict(config=config,config_sha256=config_sha,manifest_sha256=MANIFEST_SHA,
         params=sum(p.numel() for p in model.parameters()),trainable_params=sum(p.numel() for p in parameters),
         torch_version=torch.__version__,cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],cpu_affinity=sorted(os.sched_getaffinity(0)),
         optimizer=str(optimizer),runtime_recipe=getattr(runtime,'recipe',None),
         selection_boundary='Only validation enters selection. Test only after frozen.json; no train/test Dice tuning.',
         layout='NCXYZ physical cache; explicit model adapter inversion',native_reference=str(reference_root)))
    dataset=CommonPatchDataset(data['splits']['train'],roi,seed,FINGERPRINT,positive_probability=.8,
                positive_crop_mode='uniform',low_resolution_probability=0)
    sampler=EpochDrawSampler(4 if smoke else 636,seed,effective_global_batch=4)
    loader=DataLoader(dataset,batch_size=1,sampler=sampler,num_workers=config['workers'],pin_memory=True,
                persistent_workers=config['workers']>0,prefetch_factor=1 if config['workers'] else None,
                generator=torch.Generator().manual_seed(seed))
    selection=SelectionState(patience=config.get('patience_validation_checks',4),
        min_delta=config.get('min_delta',.001),min_epochs=config.get('min_epochs',20))
    adaptive_validation=bool(config.get('adaptive_validation',False))
    small_gain_threshold=float(config.get('validation_gain_switch_threshold',.05))
    small_gain_validation_checks=0
    current_validation_interval=(validation_interval(validation_every, small_gain_validation_checks)
                                         if adaptive_validation else validation_every)
    step=0;start_epoch=0;start=time.monotonic();stopped=False;last_loss=None
    last=out/'last.pt'
    if not last.exists() and runtime is not None and hasattr(runtime, 'activate_physics'):
        # Establish the frozen MARS-B parity boundary before allowing any
        # physical parameter to update. This is a validation receipt, not a
        # model-selection event and never accesses the test split.
        repo_root=Path(__file__).resolve().parents[2]
        baseline_csv=repo_root/'results/fair_benchmark_20261110/mars_b_fp32/validations/epoch_030/val_per_patient_dice.csv'
        if not baseline_csv.is_file():
            raise FileNotFoundError(f'Missing audited MARS-B parity reference: {baseline_csv}')
        baseline={row['sample_id']:float(row['mean_dice']) for row in csv.DictReader(baseline_csv.open())}
        cached_parity=out/'initial_parity'/'initial_parity_per_patient_dice.csv'
        if cached_parity.is_file() and (out/'initial_parity_cache_receipt.json').is_file():
            parity_records=list(csv.DictReader(cached_parity.open()))
            observed={row['sample_id']:float(row['mean_dice']) for row in parity_records}
            parity_mean=float(np.mean(list(observed.values())))
            parity_source='reused_verified_initial_parity_cache'
        else:
            model.eval()
            parity_records=evaluate(model,(data['splits']['val'][:1] if smoke else data['splits']['val']),reference_root,roi,precision,out,'initial_parity')
            parity_mean=float(np.mean([record['mean_dice'] for record in parity_records]))
            export_metrics(parity_records,'initial_parity',out/'initial_parity')
            observed={record['sample_id']:float(record['mean_dice']) for record in parity_records}
            parity_source='fresh_model_replay'
        if set(observed)!=set(baseline):
            raise ValueError('Initial parity patient coverage differs from MARS-B reference')
        max_delta=max(abs(observed[key]-baseline[key]) for key in observed)
        parity_tolerance=float(config.get('parity_tolerance', 1e-6))
        if max_delta>parity_tolerance:
            raise ValueError(f'Initial MARS-B parity failed: max_abs_patient_dice_delta={max_delta}; tolerance={parity_tolerance}')
        atomic_json(out/'initial_parity.json',dict(reference=str(baseline_csv),reference_mean=float(np.mean(list(baseline.values()))),
            observed_mean=parity_mean,max_abs_patient_dice_delta=max_delta,parity_tolerance=parity_tolerance,
            patients=len(observed),physics_active=False,
            tolerance_reason='FP32 CUDA/sliding-window replay tolerance; measured before physics activation',
            parity_source=parity_source))
        runtime.activate_physics()
    if last.exists():
        saved=torch.load(last,map_location='cpu',weights_only=False)
        if saved['config_sha256']!=config_sha:raise ValueError('checkpoint protocol mismatch')
        model.load_state_dict(saved['state_dict']);optimizer.load_state_dict(saved['optimizer'])
        if scheduler is not None:scheduler.load_state_dict(saved['scheduler'])
        selection.load_state_dict(saved['selection']);step=saved['update'];start_epoch=saved['epoch']
        if runtime is not None and saved.get('runtime_state') is not None:runtime.load_state_dict(saved['runtime_state'])
        random.setstate(saved['random_state']);np.random.set_state(saved['numpy_state']);torch.set_rng_state(saved['torch_rng']);torch.cuda.set_rng_state(saved['cuda_rng'])
        history_path=out/'val_history.csv'
        if history_path.is_file():
            history_rows=[row for row in csv.DictReader(history_path.open()) if int(row['update'])<=step]
            small_gain_validation_checks=consecutive_small_gain_checks(history_rows, small_gain_threshold)
            if history_rows:
                history_best=max(float(row['validation_mean_dice']) for row in history_rows)
                if selection.raw_best is None or abs(history_best-float(selection.raw_best))>1e-7:
                    raise ValueError('validation history best does not match checkpoint selection state')
            current_validation_interval=(validation_interval(validation_every, small_gain_validation_checks)
                                         if adaptive_validation else validation_every)
    atomic_json(out/'validation_cadence.json',dict(base_interval=validation_every,
        current_interval=current_validation_interval,
        small_gain_threshold=small_gain_threshold,
        small_gain_validation_checks=small_gain_validation_checks,
        switch_after=2,source='committed validation history and checkpoint selection'))
    def payload(epoch):return dict(state_dict=model.state_dict(),optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict() if scheduler else None,runtime_state=runtime.state_dict() if runtime is not None and hasattr(runtime,'state_dict') else None,selection=selection.state_dict(),update=step,epoch=epoch,
                config_sha256=config_sha,random_state=random.getstate(),numpy_state=np.random.get_state(),
                torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),validation_mean_dice=selection.raw_best)
    def progress(epoch,**extra):
        record=dict(status='training',pid=os.getpid(),model=name,epoch=epoch,optimizer_updates=step,
                patient_draws=step*4,patch_voxels=step*4*int(np.prod(roi)),max_epochs=max_epochs,loss=last_loss,
                raw_best_val=selection.raw_best,elapsed_seconds=time.monotonic()-start,
                peak_gpu_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
                cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],cpu_affinity=sorted(os.sched_getaffinity(0)),
                updated_utc=datetime.now(timezone.utc).isoformat(),
                validation_interval=current_validation_interval,
                small_gain_validation_checks=small_gain_validation_checks,**extra)
        atomic_json(out/'progress.json',record)
    progress(start_epoch)
    epoch=start_epoch-1
    frozen_training=training_is_frozen(out,selection if early_stopping else None,start_epoch)
    for epoch in range(start_epoch,max_epochs if not frozen_training else start_epoch):
        sampler.set_epoch(epoch);model.train()
        if runtime is not None and hasattr(runtime,'before_epoch'):
            runtime.before_epoch(epoch);optimizer=runtime.optimizer;scheduler=runtime.scheduler
        epoch_losses=[];optimizer.zero_grad(set_to_none=True)
        if runtime is not None and getattr(runtime,'uses_official_train_epoch',False):
            epoch_start_step=step
            def author_update(record):
                nonlocal step,last_loss
                step=epoch_start_step+record['optimizer_updates_in_epoch'];last_loss=record['loss']
                if step==1 or step%10==0:
                    progress(epoch+1)
                    print(json.dumps(dict(update=step,epoch=epoch+1,loss=last_loss,official_train_epoch=True)),flush=True)
                append_csv(out/'train_history.csv',dict(update=step,epoch=epoch+1,loss=last_loss,patients=4,lr=optimizer.param_groups[0]['lr']))
            author_result=runtime.train_epoch(loader,epoch,on_update=author_update)
            epoch_losses=[author_result['loss']]*author_result['patient_draws']
        else:
            for draw,batch in enumerate(loader):
                x,y=batch['image'].cuda(non_blocking=True),batch['label'].cuda(non_blocking=True)
                with torch.autocast('cuda',dtype=torch.bfloat16,enabled=precision=='bf16'):
                    if runtime is not None:loss=runtime.train_loss(x,y)
                    elif hasattr(model,'train_loss'):loss=model.train_loss(x,y)
                    else:loss=segmentation_loss(model(x),y)
                if not torch.isfinite(loss):raise ValueError('nonfinite training loss')
                (loss/4).backward();last_loss=float(loss.detach());epoch_losses.append(last_loss)
                if (draw+1)%4:continue
                bound=getattr(runtime,'max_grad_norm',config.get('clip_norm',1.))
                norm=torch.nn.utils.clip_grad_norm_(parameters,float('inf') if bound is None else bound,error_if_nonfinite=True)
                if step==0 and (not torch.isfinite(norm) or norm<=0):raise ValueError('no real train gradients')
                optimizer.step();optimizer.zero_grad(set_to_none=True);step+=1
                if scheduler is not None and getattr(runtime,'scheduler_interval','update')=='update':scheduler.step()
                if step==1 or step%10==0:
                    progress(epoch+1,gradient_norm_before_clip=float(norm))
                    print(json.dumps(dict(update=step,epoch=epoch+1,loss=last_loss,gradient_norm=float(norm),seconds=time.monotonic()-start)),flush=True)
                append_csv(out/'train_history.csv',dict(update=step,epoch=epoch+1,loss=last_loss,patients=4,lr=optimizer.param_groups[0]['lr']))
        if len(epoch_losses)!=(4 if smoke else 636) or step!=(epoch+1)*(1 if smoke else 159):raise ValueError('patient/update budget mismatch')
        decision=dict(stop=False)
        if should_validate(epoch, current_validation_interval):
            progress(epoch+1,stage='validation')
            records=evaluate(model,(data['splits']['val'][:1] if smoke else data['splits']['val']),reference_root,roi,precision,out,'val')
            val=float(np.mean([r['mean_dice'] for r in records]));decision=selection.observe(val,epoch+1)
            if not early_stopping:decision['stop']=False
            export_metrics(records,'val',out/'validations'/f'epoch_{epoch+1:03d}')
            append_csv(out/'val_history.csv',dict(update=step,epoch=epoch+1,validation_mean_dice=val,
                raw_best_val=selection.raw_best,patience_anchor=selection.anchor,wait=selection.wait))
            history_rows=list(csv.DictReader((out/'val_history.csv').open()))
            small_gain_validation_checks=consecutive_small_gain_checks(history_rows, small_gain_threshold)
            current_validation_interval=(validation_interval(validation_every, small_gain_validation_checks)
                                         if adaptive_validation else validation_every)
            atomic_json(out/'validation_cadence.json',dict(base_interval=validation_every,
                current_interval=current_validation_interval,
                small_gain_threshold=small_gain_threshold,
                small_gain_validation_checks=small_gain_validation_checks,
                switch_after=2,
                switch_epoch=(epoch+2 if current_validation_interval==1 else None),
                source='committed validation history and checkpoint selection'))
            if decision['save_best']:
                best_payload=payload(epoch+1);best_payload['selected_update']=step;best_payload['selected_epoch']=epoch+1;best_payload['validation_mean_dice']=val
                checkpoint(out/'best.pt',best_payload)
            atomic_json(out/'early_stop.json',dict(**selection.state_dict(),current_epoch=epoch+1,stop=decision['stop']))
        checkpoint(last,payload(epoch+1));progress(epoch+1)
        if decision['stop']:stopped=True;break
    selected=torch.load(out/'best.pt',map_location='cpu',weights_only=False);model.load_state_dict(selected['state_dict'])
    selected_sha=sha256(out/'best.pt')
    if (out/'frozen.json').exists() and json.loads((out/'frozen.json').read_text())['checkpoint_sha256']!=selected_sha:
        raise ValueError('checkpoint changed after test boundary froze')
    atomic_json(out/'frozen.json',dict(checkpoint_sha256=selected_sha,selected_update=selected['selected_update'],
                selected_epoch=selected['selected_epoch'],validation_mean_dice=selected['validation_mean_dice'],test_selection=False))
    final={}
    for split in (('val',) if smoke else ('val','test')):
        progress(epoch+1,stage='final_'+split)
        records=evaluate(model,(data['splits'][split][:1] if smoke else data['splits'][split]),reference_root,roi,precision,out,split)
        final[split]=export_metrics(records,split,out/'final_evaluation',selected_sha)
        if sha256(out/'best.pt')!=selected_sha:raise ValueError('selected checkpoint changed during final scoring')
    if name=='mars_joint_decoder':
        from tools.train_mars_joint_decoder import write_comparison
        write_comparison(out,config,final)
    atomic_json(out/'completed.json',dict(model=name,optimizer_updates=step,patient_draws=step*4,
                early_stopped=stopped,metrics=final,checkpoint_sha256=selected_sha,selected_update=selected['selected_update'],
                peak_gpu_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,elapsed_seconds=time.monotonic()-start))
    progress(epoch+1,stage='complete')
    done=json.loads((out/'progress.json').read_text());done['status']='completed';atomic_json(out/'progress.json',done)
    return final


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    try:run(json.loads(args.config.read_text()),args.output)
    except BaseException as exc:
        atomic_json(args.output/'failed.json',dict(error=repr(exc),traceback=traceback.format_exc(),pid=os.getpid(),retryable=isinstance(exc,torch.cuda.OutOfMemoryError)))
        raise


if __name__=='__main__':main()
