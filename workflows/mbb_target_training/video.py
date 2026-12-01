"""Show actual offline test acquisition snapshots with sealed image predictions."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from workflows.mbb_direct_sonographic.prepare import read_json


def run(capture, cohort, model, output):
    rows = read_json(cohort / f"{model}_original.json")["frames"]
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), 5., (1024, 640))
    if not writer.isOpened():
        raise RuntimeError("video writer unavailable")
    try:
        for row in rows:
            i = row["frame_sequence"]
            camera = cv2.imread(str(capture / f"camera/{i:03d}.jpg"))
            if camera is None:
                raise ValueError(f"camera snapshot missing for capture {i}")
            raw = np.load(capture / f"public/bmode_{i:03d}.npy", allow_pickle=False)
            lo, hi = np.percentile(raw, [5, 99.5])
            image = np.uint8(np.clip((raw - lo) / max(1e-6, hi - lo), 0, 1) * 255)
            display = cv2.resize(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), (300, 400))
            cr, cc = np.rint(2 * np.asarray(row["row_col"])).astype(int)
            color = (106, 218, 84) if row["accept"] else (66, 147, 250)
            cv2.drawMarker(display, (int(cc), int(cr)), color, markerType=cv2.MARKER_CROSS, markerSize=17)
            canvas = np.zeros((640, 1024, 3), dtype=np.uint8)
            canvas[50:560, :680] = cv2.resize(camera, (680, 510))
            canvas[100:500, 700:1000] = display
            label = "accept" if row["accept"] else "abstain"
            for text, y in ((f"Offline prospective test | frame {i:03d} | {model} {label} {row['confidence']:.3f}", 34),
                            (f"Offline label: {row['visibility'].replace('_', ' ')}", 600)):
                cv2.putText(canvas, text, (22, y), cv2.FONT_HERSHEY_SIMPLEX, .65, (220, 220, 220), 1, cv2.LINE_AA)
            writer.write(canvas)
    finally:
        writer.release()
    video = cv2.VideoCapture(str(output))
    decoded = 0
    while True:
        ok, frame = video.read()
        if not ok:
            break
        if frame.shape[:2] != (640, 1024):
            raise ValueError("decoded dimensions differ")
        decoded += 1
    video.release()
    if decoded != len(rows):
        raise ValueError("decoded source frame count differs")
    print(f"Verified {decoded} frames at 5 fps", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--model", choices=("M1", "M2"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(**vars(parser.parse_args()))
