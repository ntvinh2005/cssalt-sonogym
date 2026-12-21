"""Export local-only representative real candidate panels after frozen scoring."""
import argparse
import csv
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw

from depth_candidates import distances, opened, point_array, true_peaks
from within_image import predictions
from scipy.spatial import cKDTree


def panel(raster, raw, ref, op, top, alternative, anchor, title, revised=None):
    roi = raw[raster.y0:raster.y1, raster.x0:raster.x1]
    tiles = (("B-mode", ()), ("Expert surface", ((ref, "#51d4d1", 0),)),
             ("Frozen operational", ((ref, "#51d4d1", 0), (op, "#fa7857", 2))),
             ("Separate depth modes", ((ref, "#51d4d1", 0), (alternative, "#ffc34b", 1),
                                       (top, "#e66bc2", 2))))
    if revised is not None:
        tiles += (("A2 continuity", ((ref, "#51d4d1", 0), (revised, "#e66bc2", 2))),)
    picture = Image.new("RGB", (roi.shape[1]*len(tiles), roi.shape[0]+42), "#11181f")
    ImageDraw.Draw(picture).text((6, 6), title, fill="white")
    for index, (name, content) in enumerate(tiles):
        column = Image.fromarray(roi).convert("RGB")
        draw = ImageDraw.Draw(column)
        for values, color, radius in content:
            for y, x in np.rint(values/raster.spacing).astype(int):
                if radius:
                    draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color)
                else:
                    draw.point((x, y), fill=color)
        draw.text((8, 8), name, fill="white", stroke_width=1, stroke_fill="black")
        picture.paste(column, (index*roi.shape[1], 42))
    picture.save(anchor)


def run(args):
    evaluator, roster = opened(args)
    selected = {row["scan_id"]: row for row in roster}
    path = args.output/"a1_scans.csv"
    with path.open() as stream:
        scan_metrics = list(csv.DictReader(stream))
    dest = args.output/"local_real_panels"
    dest.mkdir(exist_ok=True)
    for protocol in ("robotic_primary", "handheld"):
        ranked = sorted((float(row["f1_1mm"]), row["scan"]) for row in scan_metrics
                        if row["arm"] == "A" and row["selection"] == protocol and row["method"] == "operational")
        # Select representative low, median, high scan, then its median-score positive frame.
        for level, (_, scan) in zip(("lowest", "median", "highest"),
                                    (ranked[0], ranked[len(ranked)//2], ranked[-1]), strict=True):
            record = selected[scan]
            cached = args.output/"probabilities"/scan
            raster = evaluator.Raster(record["modality"])
            prob = np.load(cached/"A.probability.npy", mmap_mode="r")
            with np.load(cached/"A.candidates.npz") as saved, ZipFile(args.data/f"{scan}.labels.zip") as z:
                operational = saved["operational"]
                score = saved["op_confidence"]
                entries = evaluator.file_map(z)
                frame_metrics = []
                for index, entry in enumerate(entries):
                    ref, _ = raster.mask(evaluator.metaimage(z, entry[2]))
                    if len(ref):
                        pred = point_array(raster, operational[index, None])
                        a, b = distances(pred, ref, cKDTree(ref))
                        p, r = float(np.mean(a <= 1)) if len(a) else 0, float(np.mean(b <= 1))
                        frame_metrics.append((2*p*r/(p+r) if p+r else 0, index))
                f1, idx = sorted(frame_metrics)[len(frame_metrics)//2]
                frame, image, mask, _ = entries[idx]
                ref, _ = raster.mask(evaluator.metaimage(z, mask))
                raw = evaluator.metaimage(z, image)
                peaks = true_peaks(prob[idx:idx+1], raster.valid, raster.scale)[0]
                panel(raster, raw, ref, point_array(raster, operational[idx,None]),
                      point_array(raster, peaks[:1]), point_array(raster, peaks[1:]),
                      dest/f"{protocol}_{level}_median_frame.png",
                      f"V4 A | {protocol} {level} scan | {scan} frame {frame} | operational F1@1 mm {f1:.1%}")
                if protocol == "robotic_primary" and level == "median":
                    packed = evaluator.Batch([raster.image(raw)]).images[:,0]
                    variant = predictions(prob[idx:idx+1], {"operational":operational[idx:idx+1],
                                                              "op_confidence":score[idx:idx+1]},
                                          packed,raster.valid,raster.scale)["continuity"][0]
                    panel(raster, raw, ref, point_array(raster, operational[idx,None]),
                          point_array(raster, peaks[:1]), point_array(raster, peaks[1:]),
                          dest/"robotic_perpendicular_continuity_comparison.png",
                          f"Exploratory A2 | perpendicular robot median scan and positive frame | {scan}:{frame}",
                          revised=point_array(raster,variant[None]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output", "root", "v4", "prior", "external", "data"):
        parser.add_argument("--"+key, type=Path, required=True)
    run(parser.parse_args())
