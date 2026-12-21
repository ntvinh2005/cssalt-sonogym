"""Audit supplied Van Assche reconstruction assets without inferring crop geometry from labels."""

import argparse
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image


def audit(source, reference):
    meta = json.loads((source / "dataverse-v10.json").read_text())
    files = meta["data"]["latestVersion"]["files"]
    declared = {r["dataFile"]["filename"].split(".")[0]:r["dataFile"]
                for r in files if r.get("directoryLabel")=="US/US_recon"}
    digest_counts = Counter()
    count = Counter()
    sizes,codes = set(),set()
    manifest = json.loads((reference / "manifest.json").read_text())
    expected=set()
    for entry in manifest["scans"]:
        scan = entry["scan"]
        names = [source / (scan+".baseline.zip")]
        if entry["historical_selection"] == "pilot":
            names.append(source / "pilot-baseline.zip")
        path = next((x for x in names if x.is_file()),None)
        if path is None:
            count["missing_baseline"] += 1
            continue
        count["supplied_baselines"] += 1
        if scan in declared:
            import hashlib

            h=hashlib.md5()
            with path.open("rb") as stream:
                for chunk in iter(lambda:stream.read(2**20),b""):
                    h.update(chunk)
            digest_counts["metadata_md5_matches" if h.hexdigest()==declared[scan]["md5"] else "metadata_md5_mismatch"]+=1
        else:
            digest_counts["metadata_lookup_missing"]+=1
        with np.load(reference / scan / "reference.npz") as z:
            frames, offsets = z["frames"],z["offsets"]
            positive = frames[np.diff(offsets)>0]
        with ZipFile(path) as stored:
            entries = {int(Path(name).stem):name for name in stored.namelist()
                       if name.endswith(".png") and Path(name).stem.isdecimal()}
            count["archived_mask_png"] += len(entries)
            count["annotated_frames"] += len(frames)
            count["positive_frames"] += len(positive)
            count["exact_id_matches"] += sum(int(k in entries) for k in frames)
            count["exact_positive_id_matches"] += sum(int(k in entries) for k in positive)
            count["archive_point_clouds"] += sum(name.endswith(".ply") for name in stored.namelist())
            qualified = sorted(k for k in positive if k in entries)
            for k in qualified[::max(1,len(qualified)//3)][:4]:
                image=Image.open(BytesIO(stored.read(entries[k])))
                sizes.add(tuple(image.size))
                codes.update(int(x) for x in np.unique(np.asarray(image)))
            expected.update(Path(name).parent.name for name in entries.values())
    return dict(catalog_baselines=len(declared), counts=dict(count), digest_counts=dict(digest_counts),
                filename_parent_type=sorted(expected), observed_png_wh=sorted(sizes), observed_sample_codes=sorted(codes),
                scope="Historical external output with unknown participant training overlap.",
                score_ready=False,
                rationale="Numeric file keys alone do not define crop origin, resize, orientation or a physical transformation from the 800-square supplied masks. Do not infer this transform by maximizing contour scores.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("source","reference","output"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    result=audit(a.source,a.reference)
    a.output.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    main()
