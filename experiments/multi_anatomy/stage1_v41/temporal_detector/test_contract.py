import numpy as np
import torch
from fit_temporal import TemporalDetector
from prepare_context import chain_ok

assert chain_ok(5,2,{4,5,6,7})
assert not chain_ok(5,2,{4,5,7})
assert not chain_ok(5,2,{4,5,6,7},(np.array([0,1,2,3,4,5,6,15]),2))
torch.set_num_threads(1)
model=TemporalDetector().eval()
image=torch.ones(1,1,200,150)
neighbors=torch.zeros(1,8,200,150)
mask=torch.zeros((1,8),dtype=torch.bool)
pose=torch.zeros(1,8,6)
with torch.no_grad():
    assert torch.equal(model(image,neighbors,mask,pose), model.base(image))
print("Temporal shape, missing-context fallback, ID-chain and time-gap checks passed")

from pathlib import Path
from simulation_adapter import TemporalSimulation, native_join

neighbors=native_join([10,11,12,13,14],[0,0,0,1,1])
assert neighbors[2,4]==-1
assert neighbors[1,3]==0 and neighbors[1,4]==2
run=Path("artifacts/stage1-v41/temporal_detector")
if (run/"native5_selector.json").is_file():
    actor=TemporalSimulation(run/"fits/native5/fold_00/best.pt",run/"native5_selector.json",device="cpu")
    rows,confidence,none=actor.estimate(np.zeros((5,1,200,150),dtype=np.float32),[10,11,12,13,14],[0,0,0,1,1])
    assert rows.shape==confidence.shape==none.shape==(5,150) and np.isfinite(confidence).all()
    print("Frozen native5 selector hash and same-lane nominal image actor passed")
