"""Simulation callback for the frozen native-five temporal detector."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from fit_temporal import TemporalDetector
from prepare_context import OFFSETS
from workflows.multi_anatomy.stage1_learned_surface import decode


def native_join(frames,lanes):
    """Require every native integer ID in the same executed scan lane."""
    indices={(int(lane),int(frame)):i for i,(lane,frame) in enumerate(zip(lanes,frames,strict=True))}
    if len(indices)!=len(frames):
        raise ValueError("Simulated lane/frame pairing is non-unique")
    neighbors=np.full((len(frames),len(OFFSETS)),-1,dtype=np.int64)
    for i,(lane,frame) in enumerate(zip(lanes,frames,strict=True)):
        lane,frame=int(lane),int(frame)
        for pos,offset in enumerate(OFFSETS):
            if abs(offset)>2:
                continue
            start,stop=sorted((frame,frame+offset))
            if all((lane,j) in indices for j in range(start,stop+1)):
                neighbors[i,pos]=indices[lane,frame+offset]
    return neighbors


class TemporalSimulation:
    def __init__(self,checkpoint,selector,device="cuda"):
        self.device=torch.device(device)
        settings=json.loads(Path(selector).read_text())
        digest=sha256(Path(checkpoint).read_bytes()).hexdigest()
        if settings["variant"]!="native5" or settings["fold_index"]!=0 or settings["checkpoint_sha256"]!=digest:
            raise ValueError("Native5 retention source differs from the frozen selection")
        self.threshold=float(settings["validation_threshold"])
        self.model=TemporalDetector().to(self.device).eval()
        self.model.load_state_dict(torch.load(checkpoint,map_location=self.device,weights_only=True))

    def estimate(self,images,frames,lanes):
        if images.shape[1:]!=(1,200,150) or len(images)!=len(frames):
            raise ValueError("Expected an aligned nominal 0.5 mm Model A lattice")
        neighbors=native_join(frames,lanes)
        output=[]
        with torch.inference_mode():
            for start in range(0,len(images),32):
                center=np.asarray(images[start:start+32],dtype=np.float32)
                part=neighbors[start:start+len(center)]
                supported=part>=0
                context=np.zeros((len(center),len(OFFSETS),200,150),np.float32)
                context[supported]=np.asarray(images[part[supported]])[:,0]
                args=(center,context,supported,np.zeros((len(center),8,6),np.float32))
                logits=self.model(*[torch.as_tensor(x, device=self.device) for x in args]).float()
                output.append([x.cpu().numpy() for x in decode(logits.softmax(1),2)])
        return [np.concatenate(batch) for batch in zip(*output,strict=True)]
