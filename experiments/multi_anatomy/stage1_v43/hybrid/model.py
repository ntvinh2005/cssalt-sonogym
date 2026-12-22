"""Expose Wide features and resolve candidate depths with measured spatial context."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from workflows.multi_anatomy.stage1_model_a_v2 import WideSurfaceUNet

from .pool import Spatial


def wide_features(wide, image):
    """Reproduce the original Wide readout and expose its eight decoder channels."""
    width=image.shape[-1]
    f0=wide.encoder0(F.pad(image,(0,(-width)%4,0,0),mode="replicate"))
    f1=wide.encoder1(F.max_pool2d(f0,2))
    middle=wide.middle(F.max_pool2d(f1,2))
    d1=wide.decoder1(torch.cat((f1,F.interpolate(middle,scale_factor=2)),dim=1))
    features=wide.decoder0(torch.cat((f0,F.interpolate(d1,scale_factor=2)),dim=1))[...,:width]
    summary=torch.cat((features.mean(dim=2),features.amax(dim=2)),dim=1)
    logits=torch.cat((wide.depth(features).squeeze(1),wide.none(summary)+math.log(image.shape[-2])),dim=1)
    return logits,features


def peaks(depth, valid, k, axial):
    """Find distinct within-ray modes. Ties resolve to the shallower site."""
    local=F.max_pool1d(depth.flatten(0,1)[:,None],3,1,1).reshape_as(depth)
    available=valid & (depth>=local) & (depth>1e-8)
    rows=[]
    found=[]
    for _ in range(k):
        score,row=depth.masked_fill(~available,-1).max(-1)
        live=score>=0
        rows.append(row)
        found.append(live)
        # Suppress the entire physical one-mm neighborhood, including exact ties.
        available=available & ((axial-axial[row][...,None]).abs()>1.)
    return torch.stack(rows,-1),torch.stack(found,-1)


def windows(depth, valid, rows, alive, axial):
    """Assign each eligible probability bin to at most one candidate."""
    raw=rows[...,None]+rows.new_tensor((-2,-1,0,1,2))
    in_bounds=(raw>=0)&(raw<depth.shape[-1])
    index=raw.clamp(0,depth.shape[-1]-1)
    physical=axial[index]
    distance=(physical[...,None]-axial[rows][...,None,None,:]).abs()
    nearest=distance.masked_fill(~alive[...,None,None,:],torch.inf).argmin(-1)
    use=(nearest==torch.arange(rows.shape[-1],device=rows.device)[None,None,:,None])
    eligible=use & alive[...,None] & in_bounds & torch.gather(valid,-1,index.flatten(-2)).reshape_as(index)
    local=torch.gather(depth,-1,index.flatten(-2)).reshape_as(index)*eligible
    return index,local


def compensate(depth, none, indices, local, validity, no_return):
    """Add evidence scores while retaining probability outside candidate windows."""
    change=local * torch.expm1(validity.float().clamp(-3,3))[...,None]
    shifted=depth+torch.zeros_like(depth).scatter_add(-1,indices.flatten(-2),change.flatten(-2))
    shifted_none=none*no_return.float().clamp(-3,3).exp()
    total=shifted.sum(-1)+shifted_none
    probability=torch.cat((shifted,shifted_none[...,None]),-1)/total[...,None].clamp_min(1e-12)
    return probability,local.sum(-1)*validity.float().clamp(-3,3).exp()/total[...,None].clamp_min(1e-12)


def readout(output):
    """Return one integer-lattice point per beam and its mass and no-return score."""
    if not output["context"]:
        depth=output["base_probability"][:,:-1].transpose(1,2)
        row=depth.argmax(-1)
        neighborhood=row[...,None]+row.new_tensor((-2,-1,0,1,2))
        live=(neighborhood>=0)&(neighborhood<depth.shape[-1])
        mass=(depth.gather(-1,neighborhood.clamp(0,depth.shape[-1]-1))*live).sum(-1)
        return row,mass,output["base_probability"][:,-1]
    score,index=output["mass"].max(-1)
    r=output["refined_row"].gather(-1,index[...,None]).squeeze(-1)
    row=r.round().long().clamp(0,output["valid"].shape[-2]-1)
    valid=output["valid"].transpose(1,2).gather(-1,row[...,None]).squeeze(-1)
    fallback=output["row"].gather(-1,index[...,None]).squeeze(-1)
    row=torch.where(valid,row,fallback)
    return row,score,output["probability"][:,-1]


def project(origin, basis, lateral, axial):
    return (origin[:,None,None,:]+lateral[None,:,None,None]*basis[:,None,None,:,0]
            +axial[...,None]*basis[:,None,None,:,2])


class SonoFormer(nn.Module):
    """One tracked window, with explicit F/G switches and an untracked 2D path."""
    def __init__(self,arm,width=64,voxel_mm=2.,max_regions=128):
        super().__init__()
        if arm not in "BCDEFG" or len(arm)!=1:
            raise ValueError("SonoFormer arm must be B, C, D, E, F or G")
        if width % 4:
            raise ValueError("Four attention heads require a divisible token width")
        self.arm=arm
        self.k=1 if arm=="B" else 3
        self.wide=WideSurfaceUNet()
        self.wide.requires_grad_(arm in "FG")
        self.encode=nn.Sequential(nn.Linear(17,width),nn.LayerNorm(width),nn.SiLU(),nn.Linear(width,width))
        self.spatial=Spatial(width,4,arm!="E",voxel_mm,max_regions)
        self.both=nn.Sequential(nn.Linear(width*2,width),nn.LayerNorm(width),nn.SiLU())
        self.validity=nn.Linear(width,1)
        self.no_return=nn.Linear(width,1)
        self.offset=nn.Linear(width,1)
        self.part=nn.Linear(width,5)
        self.same=nn.Linear(width,8)
        self.anchor=nn.Linear(width,2)
        for out in (self.validity,self.no_return,self.offset):
            nn.init.zeros_(out.weight)
            nn.init.zeros_(out.bias)

    def forward(self,image,origin=None,basis=None,valid=None,view_id=None,context=True,lateral=None,axial=None):
        if image.ndim!=4 or image.shape[1]!=1:
            raise ValueError("Expected one F by 1 by H by W tracked window")
        f,_,h,w=image.shape
        logits,feature=wide_features(self.wide,image)
        base_features=feature
        valid=torch.ones((f,h,w),device=image.device,dtype=torch.bool) if valid is None else valid.bool().expand(f,h,w)
        keep=torch.cat((valid,torch.ones_like(valid[:,:1])),dim=1)
        raw=logits.float().masked_fill(~keep,-torch.inf).softmax(1)
        if (origin is None)!=(basis is None):
            raise ValueError("Provide both calibrated origins and bases or neither")
        context=bool(context and origin is not None)
        if not context:
            return dict(logits=logits,features=feature,base_probability=raw,probability=raw,valid=valid,context=False)
        lateral=(torch.arange(w,device=image.device,dtype=torch.float32)-75)*.5 if lateral is None else lateral.float()
        axial=torch.arange(h,device=image.device,dtype=torch.float32)*.5 if axial is None else axial.float()
        if axial.shape != (h,) or lateral.shape != (w,):
            raise ValueError("A calibrated lateral and axial coordinate per raster index is required")
        if origin.shape != (f, 3) or basis.shape != (f, 3, 3):
            raise ValueError("Each tracked frame needs its 3D origin and probe basis")
        if view_id is not None and view_id.shape != (f,):
            raise ValueError("Provide one independent view identifier per frame")
        spacing=(axial[-1]-axial[0]) / max(1,h-1)
        inputs = raw.detach() if self.arm=="G" else raw
        if self.arm=="G":
            feature=feature.detach()
        depth=inputs[:,:-1].transpose(1,2)
        none=inputs[:,-1]
        rows,alive=peaks(depth,valid.transpose(1,2),self.k,axial)
        index,local=windows(depth,valid.transpose(1,2),rows,alive,axial)
        mass=local.sum(-1)
        norm=local/mass[...,None].clamp_min(1e-8)
        z=(norm*axial[index]).sum(-1)
        deviation=(norm*(axial[index]-z[...,None]).square()).sum(-1)
        omitted=(1-none-mass.sum(-1)).clamp_min(0)
        d=feature.permute(0,3,2,1)
        fi=torch.arange(f,device=image.device)[:,None,None,None]
        wi=torch.arange(w,device=image.device)[None,:,None,None]
        sampled=(d[fi,wi,index]*norm[...,None]).sum(-2)
        if self.arm=="D":
            sampled=torch.zeros_like(sampled)
        beam = basis[:, :, 2].float()
        direction = beam[:, None, None].expand(f, w, self.k, 3)
        detector=torch.stack((mass,none[...,None].expand_as(mass),omitted[...,None].expand_as(mass),
                              z/100, deviation/4,lateral[None,:,None].expand_as(mass)/75),dim=-1)
        token=self.encode(torch.cat((sampled,detector,direction),dim=-1))
        spatial=torch.zeros_like(token)
        if alive.any():
            # Center on a measured frame. The actor never sees absolute translation.
            relative=project(origin.float()-origin[:1].float(),basis.float(),lateral,z)
            views=torch.zeros(f,device=image.device,dtype=torch.long) if view_id is None else view_id.to(device=image.device)
            label=views[:,None,None].expand_as(alive)
            spatial[alive]=self.spatial(relative[alive],token[alive],mass[alive],label[alive]).to(spatial.dtype)
        fused=self.both(torch.cat((token,spatial),dim=-1))
        quality=(3*self.validity(fused).squeeze(-1).tanh())*alive
        no_delta=self.no_return(fused).squeeze(-1).masked_fill(~alive,-torch.inf).amax(-1)
        no_delta=torch.where(alive.any(-1),3*no_delta.tanh(),0)
        offset=(2*self.offset(fused).squeeze(-1).tanh())*alive
        refined=(z+offset).clamp(axial[0],axial[-1])
        xyz = project(origin.float(), basis.float(), lateral, refined)
        source=raw[:,:-1].transpose(1,2)
        if self.arm=="G":
            # The direct surface loss can still change the base depth/no-return probabilities.
            _,local=windows(source,valid.transpose(1,2),rows,alive,axial)
        probability,updated_mass=compensate(source,raw[:,-1],index,local,quality,no_delta)
        return dict(
            logits=logits,
            features=base_features,
            base_probability=raw,
            probability=probability.transpose(1, 2),
            row=rows,
            soft_depth=z,
            refined_row=(refined - axial[0]) / spacing.clamp_min(1e-8),
            offset=offset,
            mass=updated_mass,
            live=alive,
            xyz=xyz,
            valid=valid,
            validity=quality,
            source_mass=mass,
            omitted=omitted,
            part=self.part(fused),
            same=F.normalize(self.same(fused).float(), dim=-1),
            anchor=self.anchor(fused),
            context=True,
            axial_spacing=spacing,
            axial_origin=axial[0],
        )


def relation_logit(a,b):
    """Symmetric same-vertebra evidence for two measured tokens."""
    return 6*(a*b).sum(-1)-1.5

