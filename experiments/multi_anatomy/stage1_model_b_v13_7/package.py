"""Verify the paired review and publish the integrity-checked V13.7 archive."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from experiments.multi_anatomy.stage1_model_b_v13_1.package_review import check, digest, sealed, sha256_stream
from experiments.multi_anatomy.stage1_model_b_v13_6b.package import verify_viewer
from workflows.multi_anatomy.stage1_landmark_v137_run import CASES


def build(out):
    checkout=Path(__file__).resolve().parents[3]
    review=sealed(out/"review/review_manifest.json")
    check(out/"selection.json",review["selection_sha256"])
    if set(review["sessions"])!=set(CASES):
        raise ValueError("Requested diagnostic anatomies are incomplete")
    for sid,row in review["sessions"].items():
        if not row["exact_index_exports_verified"]:
            raise ValueError(f"Preserved geometry export absent for {sid}")
        for p,h in (row["maps_sha256"] | row["view_sha256"]).items():
            check(out/"review"/p,h)
        verify_viewer(out/"review",sid,row)
    for mode,name in (("actor","index_actor.html"),("evaluator","index.html")):
        check(out/"review"/mode/name,review["indexes"][mode])
    (out/"viewer_verification.txt").write_text(
        f"Verified {len(CASES)} geometry and index-identical actor/evaluator payload pairs. "
        "Checked separate reference data and actor repair overlays.\n")
    entries={}
    for pattern in ("*.json","*.sha256","*.txt","*.csv","*.psv","*.log","fold-*/**/*","trained-fold-*/**/*",
                    "fits/**/*","diagnostics/**/*","historical/**/*","review/**/*","single-fold-*/evaluation.*"):
        entries.update({p.relative_to(out).as_posix():p for p in out.glob(pattern)
                        if p.is_file() and not p.name.startswith("MODEL_B_V13_7_REVIEW")})
    for pattern in ("docs/research/PHASE1_MODEL_B_V13_7*.md",
                    "workflows/multi_anatomy/stage1_landmark_v137_*.py",
                    "experiments/multi_anatomy/stage1_model_b_v13_7/*",
                    "hpg/jobs/stage1_landmark_v137*.sbatch","tests/test_stage1_landmark_v137.py"):
        entries.update({p.relative_to(checkout).as_posix():p for p in checkout.glob(pattern) if p.is_file()})
    hashes={k:digest(v) for k,v in sorted(entries.items())}
    pending=out/"MODEL_B_V13_7_REVIEW.pending.zip"
    final=out/"MODEL_B_V13_7_REVIEW.zip"
    with ZipFile(pending,"w",ZIP_DEFLATED,compresslevel=3) as z:
        for name,path in sorted(entries.items()):
            z.write(path,name)
        z.writestr("SHA256SUMS","".join(f"{h}  {n}\n" for n,h in hashes.items()))
    with ZipFile(pending) as z:
        for name,h in hashes.items():
            with z.open(name) as stream:
                if sha256_stream(stream)!=h:
                    raise ValueError(f"Changed archive member {name}")
    pending.replace(final)
    checksum=digest(final)
    final.with_suffix(".zip.sha256").write_text(f"{checksum}  {final.name}\n")
    print(final,len(hashes),final.stat().st_size,checksum,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    build(p.parse_args().out)
