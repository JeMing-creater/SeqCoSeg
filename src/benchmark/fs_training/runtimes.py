"""FS task adapters around pinned author networks and pretrained loaders.

All modifications to author training conventions are explicit in fs_recipe.json.
These are comparisons on the FS protocol, not claims of published-score reproduction.
"""
import copy
import inspect
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from tools.native_reference_pack import atomic_json

from src.paths import VLM as ARCHIVE


def fs_dataset_json(count):
    return dict(name='FS',description='Existing FS patient-disjoint split; three overlapping modality-specific masks',
        channel_names={'0':'T1','1':'T1+C','2':'T2'},
        labels={'background':0,**{m:[v for v in range(1,8) if v&bit] for m,bit in zip(('T1','T1+C','T2'),(1,2,4))}},
        regions_class_order=[1,2,4],numTraining=int(count),file_ending='.nii.gz')


def multiscale_masked_loss(outputs, label, valid, weights):
    from .training import masked_loss
    if len(outputs)!=len(weights) or not any(w>0 for w in weights):
        raise ValueError('deep-supervision outputs and weights disagree')
    result=outputs[0].sum()*0
    for output,weight in zip(outputs,weights):
        if not weight:continue
        y=F.interpolate(label.float(),size=output.shape[2:],mode='nearest-exact')
        v=F.interpolate(valid.float(),size=output.shape[2:],mode='nearest-exact')
        if v.any():result=result+float(weight)*masked_loss(output,y,v)
    return result


def nnunet_fs(config,data,output):
    from methods.mars_b import official
    _,source,_=official._nnunet_source()
    for key,suffix in [('nnUNet_raw','raw'),('nnUNet_preprocessed','preprocessed'),('nnUNet_results','results')]:
        folder=output/'official_nnunet'/suffix;folder.mkdir(parents=True,exist_ok=True);os.environ[key]=str(folder)
    os.environ['nnUNet_compile']='false'
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
    plans=json.loads((official.ROOT/'configs/nnunet_resenc_l_fixed_physical_plan.json').read_text())
    plans['plans_name']='FS_ResEncL_common_physical_v1'
    plans['dataset_name']='Dataset772_FS'
    cm=plans['configurations']['3d_fullres']
    cm.update(patch_size=list(reversed(config['roi_xyz'])),batch_size=1,spacing=list(reversed(data['spacing_xyz'])),
        median_image_size_in_voxels=np.median([r['common_input_shape'][1:][::-1] for r in data['splits']['train']],axis=0).astype(int).tolist(),
        data_identifier='FS_common_physical_cache',normalization_schemes=['NoNormalization']*3)
    # Preserve the author ResEnc-L widths and block counts; anisotropic axes use
    # the same pooling geometry as the common anisotropic DynUNet reference.
    arch=cm['architecture']['arch_kwargs']
    arch['kernel_sizes']=[[1,3,3]]*3+[[3,3,3]]*3
    arch['strides']=[[1,1,1],[1,2,2],[1,2,2],[2,2,2],[2,2,2],[2,2,2]]
    trainer=nnUNetTrainer(copy.deepcopy(plans),'3d_fullres',0,fs_dataset_json(len(data['splits']['train'])),device=torch.device('cuda:0'))
    if not Path(inspect.getfile(nnUNetTrainer)).resolve().is_relative_to(source.resolve()):
        raise RuntimeError('unexpected nnU-Net source')
    trainer.num_epochs=config['max_epochs'];trainer.num_iterations_per_epoch=math.ceil(len(data['splits']['train'])/config['effective_batch'])
    trainer.batch_size=1;trainer.num_input_channels=3
    trainer.network=trainer.build_network_architecture(trainer.plans_manager,trainer.configuration_manager,3,3,trainer.enable_deep_supervision).cuda()
    trainer.optimizer,trainer.lr_scheduler=trainer.configure_optimizers()
    trainer.loss=trainer._build_loss();trainer.was_initialized=True
    atomic_json(output/'fs_nnunet_plan.json',plans)
    return official.OfficialRuntime('nnunet_resenc_l',trainer,tuple(config['roi_xyz']),dict(recipe=dict(
        official_functions=['build_network_architecture','configure_optimizers','_build_loss'],
        optimizer='SGD',lr=trainer.initial_lr,weight_decay=trainer.weight_decay,
        architecture='ResEnc-L; unchanged widths and residual block counts; FS anisotropic kernel/stride plan',
        automatic_planner_executed=False,deep_supervision_weights=list(trainer.loss.weight_factors))))


class Runtime:
    def __init__(self,model,optimizer,scheduler,recipe,author=None,mode='common',clip_norm=1.):
        self.model,self.optimizer,self.scheduler=model,optimizer,scheduler
        self.recipe,self.author,self.mode=recipe,author,mode
        self.clip_norm=clip_norm

    def before_epoch(self,epoch):
        if self.author is not None:
            self.author.before_epoch(epoch)
            self.optimizer,self.scheduler=self.author.optimizer,self.author.scheduler
        elif self.mode in ('epoch_scheduler','epoch_deep_supervision') and epoch:
            self.scheduler.step(epoch)

    def after_update(self):
        if self.author is None and self.mode not in ('epoch_scheduler','epoch_deep_supervision'):self.scheduler.step()

    def loss(self,image,label,valid):
        from .training import masked_loss
        if self.mode=='epoch_deep_supervision':
            from benchmark.fair_training.official import xyz_to_zyx,zyx_to_xyz
            outputs=self.author.trainer.network(xyz_to_zyx(image))
            if not isinstance(outputs,(list,tuple)):return masked_loss(zyx_to_xyz(outputs),label,valid)
            weights=getattr(self.author.trainer.loss,'weight_factors',None)
            if weights is None:
                weights=[1/(2**i) for i in range(len(outputs))];total=sum(weights);weights=[w/total for w in weights]
            return multiscale_masked_loss([zyx_to_xyz(o) for o in outputs],label,valid,weights)
        if self.mode=='diffusion':
            from benchmark.fair_training.official import xyz_to_zyx
            x,y,v=[xyz_to_zyx(a) for a in (image,label,valid)]
            n=self.model.network
            noisy,t,_=n(x=2*y-1,pred_type='q_sample')
            logits=n(image=x,x=noisy,pred_type='denoise',step=t)
            mse=((logits.sigmoid()-y).square()*v).sum()/v.sum().clamp_min(1)
            return 2*masked_loss(logits,y,v)+mse
        if self.mode=='sam_masked':
            return self.author.train_loss(image,label,valid)
        return masked_loss(self.model(image),label,valid)


def build_runtime(config,data,output):
    from .training import make_model
    name=config['model'];roi=tuple(config['roi_xyz']);output=Path(output)
    counts={s:len(r) for s,r in data['splits'].items()}
    common=dict(dataset='FS',split_counts=counts,spacing_xyz=data['spacing_xyz'],roi_xyz=list(roi),
        preprocessing='same image-defined physical cache as DynUNet',patient_draws_per_epoch=math.ceil(counts['train']/4)*4,
        effective_patient_batch=4,microbatch=1,max_epochs=config['max_epochs'],
        loss='annotation-masked 0.5 Dice + 0.5 BCE',official_paper_protocol_reproduced=False,
        test_enters_training_or_selection=False)
    author=None;mode='common';clip=1.
    if name=='nnunet_resenc_l':
        author=nnunet_fs(config,data,output);mode='epoch_deep_supervision';clip=12.
    elif name=='primus_m':
        from methods.mars_b import official
        author=official.build_official(name,roi,'cuda:0',output)
        # Primus architecture/transfer depends on ROI, not the factory's legacy
        # cohort metadata. Replace all epoch/dataset accounting before training.
        author.trainer.num_epochs=config['max_epochs']
        author.trainer.num_iterations_per_epoch=math.ceil(counts['train']/4)
        author.trainer.dataset_json=fs_dataset_json(counts['train'])
        mode='epoch_deep_supervision'
        common['legacy_factory_metadata_note']='Upstream bridge receipt contains GCNC accounting; this FS receipt supersedes it. FS loader is the only data source.'
    elif name=='mars_b':
        from methods.mars_b import official
        author=official.build_official(name,roi,'cuda:0',output,train_amp=False)
        # Keep the author's warmup/cosine implementation with the declared FS horizon.
        author.scheduler.max_epochs=config['max_epochs']
        mode='epoch_scheduler'
        common['precision']='float32; prior mixed-precision MARS instability avoided'
        common['loop']='shared FS microbatch loop; author pretrained loader/model/optimizer/scheduler; FS task loss'
    elif name=='sam_med3d_turbo':
        from methods.npcnet import special
        # Function default was bound before migration; provide a verified new path.
        checkpoint=special.SAM_CHECKPOINT
        special._strict_sam.__defaults__=(checkpoint,)
        author=special.build_sam_runtime(roi,'cuda:0',output)
        mode='sam_masked'
        common['scheduler_interval']='epoch'
        common.update(modality_fusion=False,prompt_policy='geometric center of every full-volume sliding window; no ground-truth prompts',
                      loop='shared FS masked objective; official SAM batch_forward and official parameter-group optimizer retained')
        clip=None
    if author is not None:
        runtime=Runtime(author.model,author.optimizer,author.scheduler,{**common,'author_recipe':author.recipe},author,mode,clip)
    else:
        model=make_model(name,roi).cuda()
        if name=='segmambav2':
            optimizer=torch.optim.SGD(model.parameters(),lr=.01,momentum=.99,nesterov=True,weight_decay=3e-5)
            total=math.ceil(counts['train']/4)*config['max_epochs']
            scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda n:(1-min(n,total)/total)**.9)
            common.update(optimizer='author SGD/Nesterov',lr=.01,weight_decay=3e-5,scheduler='polynomial exponent0.9')
        else:
            optimizer=torch.optim.AdamW(model.parameters(),lr=config['lr'],weight_decay=config['weight_decay'])
            scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=math.ceil(counts['train']/4)*config['max_epochs'])
            common.update(optimizer='AdamW',lr=config['lr'],weight_decay=config['weight_decay'])
        if name=='diffunet2023':
            mode='diffusion';common['loss']='annotation-masked author Dice + BCE + probability MSE'
        runtime=Runtime(model,optimizer,scheduler,common,mode=mode)
    atomic_json(output/'fs_recipe.json',runtime.recipe)
    return runtime
