"""Replay the frozen SonoGym Conv renderer at recorded native scanner poses."""

import copy
import hashlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import torch
import yaml

from workflows.multi_anatomy.stage1_landmark_v6_data import check, sealed

HERE = Path(__file__).resolve().parent
SENSORS = HERE.parents[2] / "source/spinal_surgery/spinal_surgery/lab/sensors"
RENDERER = SENSORS / "ultrasound/simulate_US_conv.py"
BASE = SENSORS / "cfgs/us_cfg.yaml"
CONVERSION = SENSORS / "cfgs/label_conversion.yaml"
ARMS = ("CONTROL", "E1", "E2", "E3a", "E3b")
FIELDS = ("alpha", "z", "mu0", "mu1", "s0", "Al", "fl")
PROBES = {
    "E_S_ratio": "E1", "mu0": "E2", "mu1": "E2", "s0": "E2",
    "Al": "E2", "TGC_beta": "E3a", "TGC_edge": "E3a",
    "soft_alpha": "E3b", "bone_alpha": "E3b",
}


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256("/".join(map(str, parts)).encode()).digest()[:8], "little") % (2**63)


def load_direct(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def profile(baseline, arm, key, probe=None):
    cfg = copy.deepcopy(baseline)
    rng = np.random.default_rng(stable_seed("sono-acoustics-v1", *key))
    far = key[0] == "robust"
    def u(lo, hi):
        if probe:
            q = .99
        elif far:
            q = rng.choice([0.0, 1.0])
        else:
            q = rng.uniform()
        return float(lo + (hi-lo)*q)

    def active(name):
        return probe is None or name == probe

    if arm == "E1" and active("E_S_ratio"):
        cfg["E_S_ratio"] = float(np.exp(u(np.log(8), np.log(32))))
    if arm == "E3a":
        if active("TGC_beta"):
            cfg["system_params"]["TGC_beta"] = u(.10, .30)
        if active("TGC_edge"):
            cfg["system_params"]["TGC_edge"] = u(0, .15)
    for label, tissue in cfg["label_to_ac_params_dict"].items():
        if label == 0:
            continue
        if arm == "E2" and label != 13:
            if active("mu0"):
                tissue["mu0"] *= u(.8, 1.2)
            if active("mu1"):
                tissue["mu1"] += u(-.1, .1)
            if active("s0") and tissue["s0"] == 0:
                tissue["s0"] = u(0, .1)
            if active("Al"):
                tissue["Al"] = u(.04, .16)
        if arm == "E3b":
            if label == 13 and active("bone_alpha"):
                tissue["alpha"] = u(5.85, 9.75)
            elif label != 13 and active("soft_alpha"):
                tissue["alpha"] *= u(.75, 1.25)
    return cfg


def guidance_file(public):
    acquisition = public.parent.resolve()
    return acquisition.parents[1] / "prepared/schedule" / acquisition.name / "guidance.yaml"


def ct_asset(root, label, sid):
    package = label.parent
    local = package / "ct.nii.gz"
    if local.is_file() and (package / "manifest.json").is_file():
        import json
        digest = json.loads((package / "manifest.json").read_text())["outputs"][local.name]
        check(local, digest)
        return local
    assets = sealed(root / "stage1-model-b-v5-20261204/inventory.json")["anatomies"][sid]["assets"]
    path, = (Path(p) for p in assets if Path(p).name == "ct.nii.gz")
    check(path, assets[str(path)])
    return path


def grid(lateral, depth, elevation, spacing, device):
    x, z, y = torch.meshgrid(
        torch.arange(lateral, device=device)-lateral//2,
        torch.arange(depth, device=device),
        torch.arange(elevation, device=device)-elevation//2,
        indexing="ij",
    )
    return torch.stack((x, y, z), dim=-1).reshape(-1, 3).float()*spacing


class Replay:
    def __init__(self, runtime, baseline, device):
        self.cfg = baseline
        self.device = device
        self.math = load_direct("_sonogym_isaac_math", runtime / "src/IsaacLab/source/isaaclab/isaaclab/utils/math.py")
        conv = load_direct("_sonogym_conv", RENDERER)
        self.renderer = conv.USSimulatorConv(copy.deepcopy(baseline), device)
        self.width, self.depth = baseline["image_size"]
        self.res = baseline["resolution"]
        self.spacing = .0015
        self.large = baseline["large_scale_resolution"]
        self.local = grid(self.width, self.depth, 1, self.res, device)
        self.local_large = grid(self.large, self.large, self.large, self.spacing, device)
        conversion = yaml.safe_load(CONVERSION.read_text())
        lut = np.arange(256, dtype=np.uint8)
        for source, target in conversion.items():
            lut[lut == int(source)] = int(target)
        self.lut = torch.as_tensor(lut, device=device)
        self.current = None

    def attach(self, sid, scan, volume, ct_path):
        d = self.device
        ct_image = nib.load(ct_path)
        if ct_image.shape != volume.shape or tuple(scan["sim"]["ct_range"]) != (-300, 3000):
            raise ValueError(f"{sid}: CT lattice or fixed HU transform differs")
        hu = ct_image.get_fdata()
        ct = ((np.clip(hu, -300, 3000)+300)/3300*255).astype(np.int32)
        self.ct = torch.as_tensor(ct, device=d)
        self.bound = torch.as_tensor(np.array(volume.shape)-1, device=d)
        rng = torch.Generator(device=d).manual_seed(stable_seed("spatial-fields-v1", sid))
        xz = torch.tensor(scan["sim"]["patient_xz_range"], dtype=torch.float32, device=d)[:, :2]
        x, z = xz.mean(0).int().tolist()
        at_y = np.flatnonzero(volume[x, :, z] == 120)
        surface = int(at_y[0]) if at_y.size else -1
        origin = torch.tensor([xz[0, 0].item(), surface, xz[0, 1].item()], device=d)*self.spacing
        self.T_origin = origin-max(self.width, self.depth)*self.res*.5
        self.V_origin = origin-self.large*self.spacing
        tx, tz = ((xz[1]-xz[0])*self.spacing/self.res+max(self.width, self.depth)).int().tolist()
        vx, vz = ((xz[1]-xz[0])+2*self.large).int().tolist()
        self.T = torch.randn((tx, 2*max(self.width, self.depth), tz, 2), device=d, generator=rng)
        self.V = torch.randn((vx, 3*self.large, vz), device=d, generator=rng)
        self.T_bound = torch.tensor(self.T.shape[:3], device=d)-1
        self.V_bound = torch.tensor(self.V.shape, device=d)-1

    def inputs(self, pose, archived):
        if (pose["image_origin_height_m"], pose["image_resolution_m"], pose["label_resolution_m"]) != (.133, self.res, self.spacing):
            raise ValueError("Captured sensor calibration differs")
        d = self.device
        position = torch.tensor(pose["human_to_ee_position_m"], dtype=torch.float32, device=d)
        matrix = torch.tensor(pose["human_to_ee_rotation_columns"], dtype=torch.float32, device=d)
        quat = self.math.quat_from_matrix(matrix.unsqueeze(0))[0]
        normal = self.math.matrix_from_quat(quat)[:, 2]
        center = position + .133*torch.where(normal[1] < 0, -normal, normal)
        def native(local):
            coord = self.math.transform_points(local, center, quat)/self.spacing
            return torch.minimum(coord.clamp_min(0), self.bound)
        pix = native(self.local)
        coarse = native(self.local_large)
        t = torch.minimum(((pix*self.spacing-self.T_origin)/self.res).clamp_min(0), self.T_bound)
        v = torch.minimum(((coarse*self.spacing-self.V_origin)/self.spacing).clamp_min(0), self.V_bound)
        t_planes = self.T[tuple(t.long().T)].reshape(self.width, self.depth, 2).permute(2, 1, 0)
        v_plane = self.V[tuple(v.long().T)].reshape(self.large, self.large, self.large).permute(2, 1, 0)
        ct_plane = self.ct[tuple(pix.long().T)].reshape(self.width, self.depth).T
        acoustic = self.lut[torch.as_tensor(archived.astype(np.int64), device=d)]
        # The acquisition's raw slice is the authoritative exact gather; agreement
        # with the independent replay lattice is checked before calling this method.
        if torch.argmax((acoustic > 0).int(), dim=0).min().item() > .03/self.spacing:
            raise ValueError("Archived eligible scan unexpectedly violates the slicer contact gate")
        return acoustic[None], t_planes[0:1], t_planes[1:2], v_plane, ct_plane[None], pix

    def render(self, inputs, cfg):
        sim = self.renderer
        if cfg is not self.current:
            sim.E_S_ratio = cfg["E_S_ratio"]
            sim.beta = cfg["system_params"]["TGC_beta"]
            sim.beta_edge = cfg["system_params"]["TGC_edge"]
            if cfg["label_to_ac_params_dict"] != getattr(self, "last_tissues", None):
                for label, tissue in cfg["label_to_ac_params_dict"].items():
                    sim.label_to_params_dict[label] = torch.tensor(
                        [tissue[name] for name in FIELDS], device=self.device, dtype=torch.float32
                    )
            self.last_tissues = cfg["label_to_ac_params_dict"]
            self.current = cfg
        return sim.simulate_US_image_given_rand_map(
            *inputs[:4], if_noise=False, if_ct=True, ct_img=inputs[4]
        )[0].cpu().numpy()

    def release(self):
        del self.T, self.V, self.ct
