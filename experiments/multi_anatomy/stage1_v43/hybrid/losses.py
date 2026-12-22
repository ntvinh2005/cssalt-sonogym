"""Use qualified simulation labels and positive-only real annotation sets."""

import torch
from torch.nn import functional as F

from .model import relation_logit


def _mean(values, qualified):
    weights = qualified.to(values.dtype)
    return (values * weights).sum() / weights.sum().clamp_min(1)


def _categorical(probability, target):
    depth_count=probability.shape[1]-1
    safe=target.clamp(0,depth_count).long()
    score=probability.gather(1,safe[:,None]).squeeze(1)
    return _mean(-score.clamp_min(1e-8).log(),(target>=0)&(target<=depth_count))


def real_surface(output, positive_mask):
    """Likelihood of the qualified annotated depth set. Other rays stay unknown."""
    if positive_mask.shape != output["probability"][:, :-1].shape:
        raise ValueError("Positive depth sets must align with the prediction raster")
    allowed=positive_mask.bool() & output["valid"]
    mass=(output["probability"][:, :-1] * allowed).sum(1)
    return _mean(-mass.clamp_min(1e-8).log(),allowed.any(1))


def _samples(mask, maximum):
    ids=mask.flatten().nonzero(as_tuple=True)[0]
    if len(ids)>maximum:
        pick=torch.arange(maximum,device=ids.device)*len(ids)//maximum
        return ids[pick]
    return ids


def _relation_loss(output, owner, foreground):
    chosen=_samples(foreground & (owner>0),192)
    vectors=output["same"].flatten(0,-2)[chosen]
    ids=owner.flatten()[chosen]
    xyz=output["xyz"].flatten(0,-2)[chosen]
    if len(vectors)<2:
        return vectors.sum()*0
    distances=torch.cdist(xyz.detach(),xyz.detach())
    difference=(ids[:,None]-ids[None]).abs()
    ordered=torch.ones_like(difference,dtype=torch.bool).triu(1)
    qualified=(difference<=1)&(distances<=45)&ordered
    logits=relation_logit(vectors[:,None],vectors[None])
    same=difference==0
    error=F.binary_cross_entropy_with_logits(logits,same.float(),reduction="none")
    return 0.5*(_mean(error,qualified&same)+_mean(error,qualified&~same))


def _anchor_loss(output, part, owner, foreground):
    anchor=output["anchor"].float()
    known=foreground & (part>=0) & (part<4)
    sacrum=known & (part==3)
    error=F.binary_cross_entropy_with_logits(anchor[...,0],sacrum.float(),reduction="none")
    boundary=_mean(error,known)
    sacrum_ids=_samples(sacrum,128)
    lumbar_ids=_samples(known & (owner>0) & (part<3),192)
    logits=anchor[...,1].flatten()[lumbar_ids]
    if not len(sacrum_ids) or not len(lumbar_ids):
        return boundary+logits.sum()*0
    xyz=output["xyz"].detach().flatten(0,-2)
    near=torch.cdist(xyz[lumbar_ids],xyz[sacrum_ids]).amin(1)<=40.
    # The first cranial fitting-side group supervises measured Sacrum adjacency only.
    adjacent=owner.flatten()[lumbar_ids]==1
    edge_loss=F.binary_cross_entropy_with_logits(logits,adjacent.float(),reduction="none")
    return boundary+_mean(edge_loss,near)


def simulation_losses(output, target, part, owner):
    """Return the equal-weight objective terms and candidate loss diagnostics.

    The training target encoding is 0..H-1 (depth), H (NONE), -100
    (unknown). Lumbar anatomical parts are 0..2, Sacrum is 3, unknown
    is -1. Positive lumbar owner labels and Sacrum association labels
    are training-only. Never pass any of these labels to `forward`.
    """
    if any(x.shape != output["probability"][:, 0].shape for x in (target,part,owner)):
        raise ValueError("Simulation labels must be aligned per-ray")
    base=_categorical(output["base_probability"],target)
    corrected=_categorical(output["probability"],target)
    surface=(base+corrected)*0.5
    zero=surface*0
    if not output["context"]:
        return dict(surface=surface,part=zero,relation=zero,anchor=zero,validity=zero,depth=zero)

    depth_count=output["probability"].shape[1]-1
    positive=(target>=0)&(target<depth_count)
    known=(target>=0)&(target<=depth_count)
    part=part[...,None].expand_as(output["row"])
    owner=owner[...,None].expand_as(output["row"])
    target_depth=target[...,None]*output["axial_spacing"]+output["axial_origin"]
    candidate_depth=output["row"]*output["axial_spacing"]+output["axial_origin"]
    distance=(candidate_depth-target_depth).abs()
    foreground=output["live"] & positive[...,None] & (distance<=1.)
    validity=F.binary_cross_entropy_with_logits(output["validity"],foreground.float(),reduction="none")
    validity=_mean(validity,output["live"] & known[...,None])
    physical=output["refined_row"]*output["axial_spacing"]+output["axial_origin"]
    refine=F.smooth_l1_loss(physical,target_depth.expand_as(physical),reduction="none")
    depth=_mean(refine,output["live"] & positive[...,None] & (distance<=3.))
    semantic_target=torch.where(foreground,part,4).clamp(0,4)
    semantic_logit=output["part"].float().flatten(0,-2)
    semantic=F.cross_entropy(semantic_logit,semantic_target.flatten().long(),reduction="none").reshape_as(part)
    semantic_mask=output["live"] & known[...,None] & (~foreground | ((part>=0)&(part<4)))
    return dict(surface=surface+.25*(validity+depth),part=_mean(semantic,semantic_mask),
                relation=_relation_loss(output,owner,foreground),
                anchor=_anchor_loss(output,part,owner,foreground),validity=validity,depth=depth)

