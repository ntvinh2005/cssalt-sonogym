"""Reproduce s0461 agreement and render the unresolved native-CT review."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import nibabel as nib
import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else stream_digest(file)


def stream_digest(file):
    hasher = hashlib.sha256()
    for chunk in iter(lambda: file.read(1048576), b""):
        hasher.update(chunk)
    return hasher.hexdigest()


def read(path):
    return json.loads(path.read_text())


def check(path, expected):
    actual = digest(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return {"path": str(path), "sha256": actual}


def verify_reader(root):
    seal = root / "SHA256SUMS"
    expected = dict((name.removeprefix("./"), sha)
                    for sha, name in (line.split(maxsplit=1) for line in seal.read_text().splitlines()))
    for name in ("annotation.npz", "metadata.json", "rationale.md"):
        relative = f"s0461/{name}"
        check(root / relative, expected[relative])
    for name, sha in expected.items():
        if name.startswith("s0461/") and name.endswith(".png"):
            check(root / name, sha)
    return {"seal": {"path": str(seal), "sha256": digest(seal)},
            "annotation": check(root / "s0461/annotation.npz", expected["s0461/annotation.npz"])}


def write_cloud(path, points):
    with path.open("w") as file:
        file.write(f"ply\nformat ascii 1.0\nelement vertex {len(points)}\nproperty double x\nproperty double y\nproperty double z\nend_header\n")
        np.savetxt(file, points, fmt="%.15g")


def draw_ct(out, ct, mask4, mask5, clouds, far, labeled):
    view_layout = [(0, "Sagittal", [153, 154, 155, 156, 157]),
                   (1, "Coronal", [108, 109, 110, 111, 112]),
                   (2, "Axial", [157, 158, 159, 160, 161])]
    low, high = [146, 102, 151], [163, 118, 169]
    fig, panels = plt.subplots(3, 5, figsize=(16, 10), layout="constrained")
    for row, (axis, name, values) in enumerate(view_layout):
        h, v = [i for i in range(3) if i != axis]
        xv, yv = np.arange(low[h], high[h]), np.arange(low[v], high[v])
        for panel, value in zip(panels[row], values, strict=True):
            slices = [slice(low[k], high[k]) for k in range(3)]
            slices[axis] = value
            bounds = (xv[0] - .5, xv[-1] + .5, yv[0] - .5, yv[-1] + .5)
            panel.imshow(ct[tuple(slices)].T, origin="lower", cmap="gray", vmin=-100, vmax=850,
                         extent=bounds, interpolation="none")
            if labeled:
                for mask, color in [(mask4, "#ffaa3d"), (mask5, "#acbaff")]:
                    small = mask[tuple(slices)].T
                    if small.any() and not small.all():
                        panel.contour(xv, yv, small, levels=[.5], colors=[color], linewidths=.75)
                for key, style in [("A_u", "#2dd3e6"), ("B_u", "#ff63ae")]:
                    pts = clouds[key]
                    near = np.abs(pts[:, axis] - value) <= .5 + 1e-7
                    panel.scatter(pts[near, h], pts[near, v], s=11, c=style, marker="x", linewidths=.65, alpha=.62)
                for key, color in [("A", "#2dd3e6"), ("B", "#ff63ae"), ("shared", "#d3f860")]:
                    pts = clouds[key]
                    near = np.abs(pts[:, axis] - value) <= .5 + 1e-7
                    panel.scatter(pts[near, h], pts[near, v], s=15, facecolors="none",
                                  edgecolors=color, linewidths=.82)
                for source_index in far:
                    location = clouds["A"][source_index]
                    if abs(location[axis] - value) <= .5 + 1e-7:
                        panel.annotate(str(source_index), location[[h, v]], xytext=(4, -5),
                                       textcoords="offset points", color="white", fontsize=7)
            panel.set(title=f"{name} {'ijk'[axis]}={value}", xlim=bounds[:2], ylim=bounds[2:])
            panel.tick_params(labelsize=7)
    subtitle = ("A cyan, B pink, uncertainty crosses, shared faces green, L4 orange, L5 lavender"
                if labeled else "Unmodified CT intensities with native slice indices")
    fig.suptitle(f"s0461 · native CT 1.5 mm RAS\n{subtitle}", fontsize=15)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def draw_mesh(out, meshes, clouds, far):
    origin = clouds["shared"].mean(0)
    fig = plt.figure(figsize=(14, 6), layout="constrained")
    limits = np.array([[-9., -10., -8.], [9., 10., 12.]])
    for n, (elev, azim) in enumerate(((22, -135), (24, 35)), 1):
        ax = fig.add_subplot(1, 2, n, projection="3d")
        for mesh, color, alpha in zip(meshes, ("#d9a669", "#8d9abd"), (.28, .23), strict=True):
            verts = np.asarray(mesh.points) - origin
            index = mesh.faces.reshape(-1, 4)[:, 1:]
            centers = verts[index].mean(1)
            near = np.all((centers >= limits[0]) & (centers <= limits[1]), axis=1)
            ax.add_collection3d(Poly3DCollection(verts[index[near]], facecolor=color, edgecolor="none", alpha=alpha))
        for key, color, marker in [("A", "#087997", "o"), ("B", "#bd2475", "o"),
                                   ("A_u", "#087997", "x"), ("B_u", "#bd2475", "x"),
                                   ("shared", "#4a8200", "s")]:
            ax.scatter(*(clouds[key] - origin).T, c=color, marker=marker, s=16, depthshade=False)
        for i in far:
            ax.text(*(clouds["A"][i] - origin), str(i), fontsize=7)
        ax.set(xlim=limits[:, 0], ylim=limits[:, 1], zlim=limits[:, 2],
               xlabel="Right (mm)", ylabel="Anterior (mm)", zlabel="Superior (mm)")
        ax.set_box_aspect(np.ptp(limits, axis=0))
        ax.view_init(elev, azim)
    fig.legend(handles=[
        Line2D([], [], marker="o", color=c, linestyle="None", label=label)
        for c, label in [("#087997", "Reader A"), ("#bd2475", "Reader B"), ("#4a8200", "Shared native L5 faces"),
                         ("#d9a669", "L4 surface"), ("#8d9abd", "L5 surface")]
    ], loc="outside lower center", ncols=5)
    fig.suptitle("s0461 · local surfaces and independently drawn samples · shared-face centroid as origin")
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main(args):
    prior, package, checkout, out = (value.resolve() for value in (args.prior, args.package, args.checkout, args.output))
    sys.path.insert(0, str(checkout))
    sys.path.insert(0, str(checkout / "source/spinal_surgery"))
    sys.path.insert(0, str(checkout / "source/spinal_surgery/spinal_surgery/evaluation"))
    sys.path.insert(0, str(checkout / "workflows/two_stage_navigation"))
    from workflows.mbb_direct_target_learning.annotation_gate import area_statistics, geometry_metrics
    from workflows.mbb_observed_surface.audit import exposed_faces

    sources = [prior / f"reader-{name.lower()}" for name in ("A", "B")]
    provenance = {name: verify_reader(source) for name, source in zip(("A", "B"), sources, strict=True)}
    comparison = prior / "comparison/s0461"
    previous_seals = read(comparison.parent / "review_agreement.json")["reader_seals"]
    for name in ("A", "B"):
        assert provenance[name]["seal"]["sha256"] == previous_seals[name]
    data = [np.load(source / "s0461/annotation.npz", allow_pickle=False) for source in sources]
    meta_a, meta_b = [read(source / "s0461/metadata.json") for source in sources]
    for key, source in meta_a["sources"].items():
        provenance[key] = check(Path(source["path"]), source["sha256"])
    for key, source in meta_b["source_inputs"].items():
        provenance[f"B_{key}"] = check(Path(source["path"]), source["sha256"])
    for left, right in (("native_ct", "native_ct"), ("native_l4_mask", "native_mask_L4"),
                        ("native_l5_mask", "native_mask_L5")):
        assert provenance[left]["sha256"] == provenance[f"B_{right}"]["sha256"]
    manifest = read(package / "manifest.json")
    for key in ("combined_label_map.nii.gz", "transforms.json", "vertebrae_L5.stl"):
        provenance["simulator_" + key] = check(package / key, manifest["outputs"][key])
    prior_result = comparison / "A_vs_B/annotation_agreement.json"
    frozen = comparison / "phase32_frozen_settings.json"
    provenance["comparison"] = {"path": str(prior_result), "sha256": digest(prior_result)}
    provenance["frozen_protocol"] = check(frozen, read(prior_result)["config_sha256"])
    assert read(prior_result)["reasons"] == ["surface_distance"]
    rules = read(frozen)["annotation"]
    ct_image, l4_image, l5_image = [nib.load(provenance[k]["path"]) for k in ("native_ct", "native_l4_mask", "native_l5_mask")]
    processed = nib.load(package / "combined_label_map.nii.gz")
    affine = ct_image.affine
    transforms = read(package / "transforms.json")
    np.testing.assert_allclose(
        np.stack([l4_image.affine, l5_image.affine, processed.affine, transforms["image_to_ct_ras_mm"],
                  meta_a["native_index_to_ct_ras_mm"], meta_b["source_ct_affine"], data[1]["ct_affine"]]),
        np.broadcast_to(affine, (7, 4, 4)), atol=1e-7, rtol=0)
    mask4, mask5 = [np.asarray(image.dataobj) == 1 for image in (l4_image, l5_image)]
    face_i, axes = exposed_faces(mask5)
    faces = nib.affines.apply_affine(affine, face_i)
    weights = area_statistics(faces, axes, affine)
    a, b = [item["annotation_core"] for item in data]
    au, bu = [item["annotation_uncertainty_region"] for item in data]
    ia, ib = [cKDTree(core).query(faces)[0] <= rules["consensus_match_mm"] for core in (a, b)]
    common = ia & ib
    shared = faces[common]
    metrics = geometry_metrics(a, b, faces, weights, 1.5, rules["surface_membership_mm"])
    np.testing.assert_allclose(metrics["directed_p95_mm"], read(prior_result)["metrics"]["directed_p95_mm"], rtol=0, atol=1e-12)
    errs = {}
    to_robot = np.asarray(transforms["index_to_robot_base_m_at_configured_reset"])
    orientation = to_robot[:3, :3] / .0015
    np.testing.assert_allclose(orientation.T @ orientation, np.eye(3), rtol=0, atol=1e-7)
    np.testing.assert_allclose(np.linalg.det(orientation), 1, rtol=0, atol=1e-7)
    inverse = np.linalg.inv(affine)
    meshes = [pv.read(meta_b["source_inputs"][f"native_mesh_L{i}"]["path"]) for i in [4, 5]]
    sim_mesh = pv.read(package / "vertebrae_L5.stl")
    sim_mesh.points = nib.affines.apply_affine(affine, sim_mesh.points)
    regions = dict(A=a, A_u=au, B=b, B_u=bu, shared=shared)
    by_index = {name: nib.affines.apply_affine(inverse, points) for name, points in regions.items()}
    for name, points in regions.items():
        indices = by_index[name]
        robot = nib.affines.apply_affine(to_robot, indices)
        recovered = nib.affines.apply_affine(affine, nib.affines.apply_affine(np.linalg.inv(to_robot), robot))
        saved_ijk = {"A":(0,"annotation_core_native_ijk"), "A_u":(0,"annotation_uncertainty_region_native_ijk"),
                     "B":(1,"annotation_core_ijk"), "B_u":(1,"annotation_uncertainty_region_ijk")}.get(name)
        errs[name] = {"native_index_to_ras_error_mm_max": float(np.linalg.norm(nib.affines.apply_affine(affine, data[saved_ijk[0]][saved_ijk[1]])-points, axis=1).max()) if saved_ijk else None,
                      "ct_ras_robot_ras_roundtrip_error_mm_max": float(np.linalg.norm(recovered-points,axis=1).max())}
        for mesh, key in [(meshes[0], "native_L4"), (meshes[1], "native_L5"), (sim_mesh, "simulator_L5")]:
            _, nearest = mesh.find_closest_cell(points, return_closest_point=True)
            gap = np.linalg.norm(nearest - points, axis=1)
            errs[name].update({f"{key}_mesh_min_mm": float(gap.min()), f"{key}_mesh_max_mm": float(gap.max())})
    with (out / "core_point_accounting.csv").open("w", newline="") as q:
        writer = csv.writer(q)
        writer.writerow(["reader", "source_row_zero_based", "i", "j", "k", "R_mm", "A_mm", "S_mm",
                         "nearest_other_core_row_zero_based", "other_core_distance_mm", "nearest_other_uncertain_row_zero_based",
                         "other_uncertain_distance_mm", "beyond_shared_matching_distance", "beyond_agreement_limit"])
        for name, core, other, uncertain in [("A", a, b, bu), ("B", b, a, au)]:
            dist, nearest = cKDTree(other).query(core)
            udist, unearest = cKDTree(uncertain).query(core)
            for i, point in enumerate(core):
                writer.writerow([name, i, *by_index[name][i], *point, nearest[i], dist[i], unearest[i], udist[i],
                                 dist[i] > rules["consensus_match_mm"], dist[i] > rules["max_bidirectional_p95_mm"]])
    a_distance, _ = cKDTree(b).query(a)
    bad = np.flatnonzero(a_distance > rules["max_bidirectional_p95_mm"])
    np.savez_compressed(out / "review_geometry_RAS_mm.npz", reader_a_core=a, reader_b_core=b,
                        reader_a_uncertainty=au, reader_b_uncertainty=bu, shared_review_only=shared,
                        only_a_supported_faces=faces[ia & ~ib], only_b_supported_faces=faces[ib & ~ia],
                        a_rows_beyond_agreement_limit=bad)
    write_cloud(out / "shared_review_only_RAS_mm.ply", shared)
    with (out / "candidate_face_accounting.csv").open("w", newline="") as q:
        writer = csv.writer(q)
        writer.writerow(["i", "j", "k", "R_mm", "A_mm", "S_mm", "reader_a_distance_mm", "reader_b_distance_mm", "disposition"])
        da, db = [cKDTree(points).query(faces)[0] for points in (a, b)]
        for i in np.flatnonzero(ia | ib):
            writer.writerow([*face_i[i], *faces[i], da[i], db[i],
                             "shared_review_only" if common[i] else "reader_a_only" if ia[i] else "reader_b_only"])
    draw_ct(out / "native_ct.png", np.asarray(ct_image.dataobj), mask4, mask5, by_index, bad, False)
    draw_ct(out / "native_ct_annotation_disagreement.png", np.asarray(ct_image.dataobj),
            mask4, mask5, by_index, bad, True)
    draw_mesh(out / "native_mesh_annotation_disagreement.png", meshes, regions, bad)
    lo, hi = [145, 101, 150], [165, 119, 170]
    crop = tuple(slice(x, y) for x, y in zip(lo, hi, strict=True))
    crop_transform = affine.copy()
    crop_transform[:3, 3] = nib.affines.apply_affine(affine, lo)
    np.savez_compressed(out / "native_ct_review_crop.npz", ct_hu=np.asarray(ct_image.dataobj[crop]),
                        native_l4=mask4[crop], native_l5=mask5[crop], crop_ijk_to_ras_mm=crop_transform,
                        native_offset_ijk=lo)
    result = {"status": "PENDING_REVIEW", "clinical_anatomical_validation": "NOT_ESTABLISHED",
              "target_reference_established": False, "frozen_limit_mm": rules["max_bidirectional_p95_mm"],
              "comparison": metrics, "core_point_count": {"reader_a": len(a), "reader_b": len(b)},
              "uncertainty_point_count": {"reader_a": len(au), "reader_b": len(bu)},
              "shared_review_only_face_count": int(common.sum()),
              "shared_review_only_area_mm2": float(weights[common].sum()),
              "exclusive_face_count": {"reader_a": int((ia & ~ib).sum()), "reader_b": int((ib & ~ia).sum())},
              "a_rows_beyond_agreement_limit": bad.tolist(), "transforms": errs,
              "a_rows_beyond_agreement_limit_within_1p5mm_of_b_uncertainty": bad[
                  cKDTree(bu).query(a[bad])[0] <= 1.5].tolist(),
              "source_native_shape": list(ct_image.shape), "source_native_spacing_mm": list(map(float, ct_image.header.get_zooms())),
              "source_native_affine": affine.tolist(), "provenance": provenance}
    (out / "review_metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "package", "checkout", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    main(parser.parse_args())
