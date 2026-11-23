from pathlib import Path
import sys
import torch
from torch import nn
from torch.nn import functional as F
from src.paths import BENCHMARK as ROOT


def source_dir(name):
    path = ROOT / 'third_party' / name
    if path.is_dir():
        return path
    raise FileNotFoundError(f'Official source missing: {path}')


class DiffusionAdapter(nn.Module):
    def __init__(self,model):
        super().__init__();self.network=model
        from guided_diffusion.gaussian_diffusion import get_named_beta_schedule
        from guided_diffusion.respace import SpacedDiffusion,space_timesteps
        base=model.diffusion
        # The author BraTS constructor defaults to50 inference steps. Freeze
        # the benchmark's declared25-step adaptation without changing training.
        model.sample_diffusion=SpacedDiffusion(use_timesteps=space_timesteps(1000,[25]),
            betas=get_named_beta_schedule('linear',1000),model_mean_type=base.model_mean_type,
            model_var_type=base.model_var_type,loss_type=base.loss_type,
            rescale_timesteps=base.rescale_timesteps)
    def forward(self,image):
        image=image.permute(0,1,4,3,2).contiguous()
        n=self.network;emb=n.embed_model(image)
        y=n.sample_diffusion.ddim_sample_loop(n.model,(image.shape[0],3,*image.shape[2:]),model_kwargs={'image':image,'embeddings':emb})['pred_xstart']
        return y.permute(0,1,4,3,2).contiguous()
    def train_loss(self,image,label):
        from monai.losses import DiceLoss
        image=image.permute(0,1,4,3,2).contiguous();label=label.permute(0,1,4,3,2).contiguous()
        noisy,t,_=self.network(x=2*label-1,pred_type='q_sample')
        logits=self.network(image=image,x=noisy,pred_type='denoise',step=t)
        return DiceLoss(sigmoid=True)(logits,label)+F.binary_cross_entropy_with_logits(logits,label)+F.mse_loss(logits.sigmoid(),label)


def build(roi):
    path = source_dir('Diff-UNet') / 'BraTS2020'
    sys.path.insert(0, str(path))
    from unet.basic_unet import BasicUNetEncoder
    from unet.basic_unet_denose import BasicUNetDe
    from guided_diffusion.gaussian_diffusion import get_named_beta_schedule, ModelMeanType, ModelVarType, LossType
    from guided_diffusion.respace import SpacedDiffusion, space_timesteps
    from guided_diffusion.resample import UniformSampler
    tree = ast.parse((path / 'train.py').read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'DiffUNet')
    namespace = dict(nn=nn, torch=torch, number_modality=3, number_targets=3,
                     BasicUNetEncoder=BasicUNetEncoder, BasicUNetDe=BasicUNetDe,
                     get_named_beta_schedule=get_named_beta_schedule,
                     ModelMeanType=ModelMeanType, ModelVarType=ModelVarType, LossType=LossType,
                     SpacedDiffusion=SpacedDiffusion, space_timesteps=space_timesteps,
                     UniformSampler=UniformSampler)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(path / 'train.py'), 'exec'), namespace)
    return DiffusionAdapter(namespace['DiffUNet']().train())
