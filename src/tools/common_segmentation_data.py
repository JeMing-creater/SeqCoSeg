"""Model-independent patient draws, physical-grid patches and stateless augmentation."""
import hashlib
import math

import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, Sampler

from tools.lossless_slab_cache import SlabCase


def _seed(*values):
    payload=':'.join(str(v) for v in values).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], 'little') % (2**63)


class EpochDrawSampler(Sampler):
    """One shared permutation, padded to whole effective batches, rank-strided.

    Tokens carry(epoch, global draw position, row index), so worker count and
    microbatch partition cannot alter the per-patient augmentation seed.
    """
    def __init__(self, size, seed, epoch=0, world_size=1, rank=0, effective_global_batch=4):
        if (size < 1 or world_size < 1 or not 0 <= rank < world_size
                or effective_global_batch < 1 or effective_global_batch % world_size):
            raise ValueError('invalid cohort/rank/effective batch')
        self.size, self.seed, self.epoch = size, seed, epoch
        self.world_size, self.rank = world_size, rank
        self.total = math.ceil(size/effective_global_batch)*effective_global_batch

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.total//self.world_size

    def __iter__(self):
        generator=torch.Generator().manual_seed(_seed(self.seed,'order',self.epoch))
        order=torch.randperm(self.size,generator=generator).tolist()
        return iter((self.epoch, draw, order[draw % self.size])
                    for draw in range(self.rank,self.total,self.world_size))


class CommonPatchDataset(Dataset):
    def __init__(self, rows, roi, seed, expected_fingerprint, positive_probability=.8,
                 positive_crop_mode='uniform', augment=True, low_resolution_probability=.25):
        self.rows=list(rows);self.roi=tuple(roi);self.seed=seed
        self.expected_fingerprint=expected_fingerprint
        if not self.rows or any(r['split']!='train' for r in self.rows):
            raise ValueError('training dataset must contain training rows only')
        if (len(self.roi)!=3 or min(self.roi)<1 or not 0<=positive_probability<=1
                or positive_crop_mode not in ('uniform','bounded')
                or not 0<=low_resolution_probability<=1):
            raise ValueError('invalid crop/augmentation configuration')
        self.positive_probability=positive_probability;self.positive_crop_mode=positive_crop_mode
        self.augment=augment;self.low_resolution_probability=low_resolution_probability

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, token):
        epoch, draw, index=token
        row=self.rows[index];reader=SlabCase(row['common_cache_path'])
        provenance=reader.metadata['provenance']
        if provenance['sample_id']!=row['sample_id'] or provenance['protocol_fingerprint']!=self.expected_fingerprint:
            raise ValueError('sample identity or preprocessing fingerprint mismatch')
        draw_seed=_seed(self.seed,epoch,draw,row['sample_id'])
        generator=torch.Generator().manual_seed(draw_seed)
        label=torch.from_numpy(reader.read('label'))
        original_shape=tuple(label.shape[1:])
        padding=tuple(v for n,w in reversed(list(zip(original_shape,self.roi))) for v in (0,max(0,w-n)))
        if any(padding):label=F.pad(label,padding)
        shape=tuple(label.shape[1:])
        use_positive=bool(label.any()) and torch.rand((),generator=generator).item()<self.positive_probability
        if use_positive:
            positions=torch.nonzero(label.any(dim=0).reshape(-1),as_tuple=False).flatten()
            position=int(positions[torch.randint(len(positions),(),generator=generator)])
            center=(position//(shape[1]*shape[2]),(position//shape[2])%shape[1],position%shape[2])
        else:
            center=tuple(int(torch.randint(n,(),generator=generator)) for n in shape)
        starts=[]
        for coordinate,n,width in zip(center,shape,self.roi):
            offset=int(torch.randint(width,(),generator=generator))
            if use_positive and self.positive_crop_mode=='bounded':offset=width//4+offset//2
            starts.append(max(0,min(n-width,coordinate-offset)))
        slices=tuple(slice(start,start+width) for start,width in zip(starts,self.roi))
        target=label[(slice(None),*slices)].contiguous().float()
        image=torch.zeros((3,*self.roi),dtype=torch.float32)
        end=[min(start+width,n) for start,width,n in zip(starts,self.roi,original_shape)]
        if all(stop>start for start,stop in zip(starts,end)):
            slab=torch.from_numpy(reader.read('image',starts[2],end[2]))
            image[:,:end[0]-starts[0],:end[1]-starts[1],:end[2]-starts[2]]=slab[:,starts[0]:end[0],starts[1]:end[1]].float()
        if self.augment:
            for axis in (1,2,3):
                if torch.rand((),generator=generator).item()<.5:
                    image=torch.flip(image,(axis,));target=torch.flip(target,(axis,))
            for channel in range(3):
                valid=image[channel]!=0
                if valid.any():
                    scale=.9+.2*torch.rand((),generator=generator).item()
                    shift=-.1+.2*torch.rand((),generator=generator).item()
                    noise=torch.randn(image[channel].shape,generator=generator)*.02
                    image[channel]=torch.where(valid,image[channel]*scale+shift+noise,image[channel])
            image=random_low_resolution_xy(image,generator,self.low_resolution_probability)
        return dict(image=image.contiguous(),label=target.contiguous(),sample_id=row['sample_id'],
                    epoch=epoch,draw_id=draw,draw_seed=draw_seed,crop_starts=torch.tensor(starts),
                    positive_branch=bool(use_positive))


def random_low_resolution_xy(image,generator,probability=.25,channel_probability=.5):
    if not 0<=probability<=1 or not 0<=channel_probability<=1:
        raise ValueError('invalid low-resolution augmentation probability')
    if probability==0 or channel_probability==0 or torch.rand((),generator=generator).item()>=probability:
        return image
    result=image.clone()
    for channel in range(3):
        if torch.rand((),generator=generator).item()<channel_probability:
            scale=.5+.5*torch.rand((),generator=generator).item()
            original=image[channel:channel+1].permute(3,0,1,2)
            size=tuple(max(1,round(n*scale)) for n in image.shape[1:3])
            down=F.interpolate(original,size=size,mode='bilinear',align_corners=False,antialias=True)
            up=F.interpolate(down,size=image.shape[1:3],mode='bilinear',align_corners=False)
            restored=up.permute(1,2,3,0).contiguous()
            result[channel:channel+1]=torch.where(image[channel:channel+1]!=0,restored,torch.zeros_like(restored))
    return result
