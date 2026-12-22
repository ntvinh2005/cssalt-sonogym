"""Residual evidence on the native lattice. Keep the V43 spatial encoder unchanged."""
import torch
from ..stage1_v43.hybrid import model as legacy
from workflows.multi_anatomy.stage1_learned_surface import decode


def readout(out):
    return decode(out['probability'] if out['context'] else out['base_probability'], 2)


def accept(out):
    row, score, none = readout(out)
    return row, score, (score >= .45) & (score > none)


def residual(logits, valid, rows, alive, gain, slope, none):
    # Partition *updates* only. Even bins between neighboring peaks participate
    # in the unmodified legacy confidence sum at the final winning pixel.
    depth = torch.ones_like(logits[:, :-1].transpose(1,2), dtype=torch.float)
    axial = torch.arange(depth.shape[-1], device=depth.device) * .5
    index, support = legacy.windows(depth, valid.transpose(1,2), rows, alive, axial)
    change = gain.float()[...,None] + slope.float()[...,None]*(index-rows[...,None])*.5
    delta = torch.zeros_like(depth).scatter_add(-1,index.flatten(-2),(support*change).flatten(-2))
    corrected = logits.float() + torch.cat((delta.transpose(1,2),none.float()[:,None]),1)
    mask = torch.cat((valid, torch.ones_like(valid[:,:1])),1)
    return corrected.masked_fill(~mask,-torch.inf).softmax(1)


class Refiner(legacy.SonoFormer):
    def __init__(self, arm='F', k=3, **kwargs):
        # G is detached only on anatomy backward. The surface graph must stay intact.
        super().__init__('F' if arm=='G' else arm, **kwargs)
        self.k=k

    def forward(self,image,origin=None,basis=None,valid=None,view_id=None,context=True,lateral=None,axial=None):
        capture=[]
        hook=self.no_return.register_forward_hook(lambda module, args, value: capture.append(value))
        try:
            out=super().forward(image,origin,basis,valid,view_id,context,lateral,axial)
        finally:
            hook.remove()
        if not out['context']:
            return out
        live=out['live']
        delta=capture[0].squeeze(-1).masked_fill(~live,-torch.inf).amax(-1)
        out['none_delta']=torch.where(live.any(-1),3*delta.tanh(),0)
        probability=residual(out['logits'],out['valid'],out['row'],live,out['validity'],out['offset'],out['none_delta'])
        out['probability']=probability
        row,_,_=readout(out)
        distance=(out['row']-row[...,None]).abs().masked_fill(~live,1000)
        source=distance.argmin(-1)
        # Legacy infer() uses argmax of this field to gather semantic features.
        out['mass']=torch.nn.functional.one_hot(source,self.k).float()*live
        lateral=(torch.arange(image.shape[-1],device=image.device)-75)*.5 if lateral is None else lateral
        xyz=legacy.project(origin.float(),basis.float(),lateral,row[...,None]*.5)
        out['xyz']=xyz.expand_as(out['xyz'])
        out['candidate_xyz']=legacy.project(origin.float(),basis.float(),lateral,out['row']*.5)
        out['refined_row']=out['row'].float()
        return out
