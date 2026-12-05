"""Compare the two objectives on the frozen s0010 measured cloud."""

import sys
from pathlib import Path

import torch

from .stage1_landmark_v51_train import train

if __name__=="__main__":
    paths=list(map(Path,sys.argv[1:]))
    torch.set_num_threads(2)
    print(torch.__version__,torch.cuda.get_device_name(),flush=True)
    for reduction in ("historical","balanced"):
        train(*paths,reduction,61,"cuda",one_cloud=True)
