"""Score saved measured predictions once all fold selections have been frozen."""

from .common import *
from .evaluate import metrics, validation_score
from .data import scene
from ..stage1_v44_1.metrics import summary
from workflows.multi_anatomy.stage1_landmark_v34_repair import read_map
from itertools import combinations
import csv


def main():
    runtime("report")
    bank, _ = inventory()
    cases = {}
    correct = {}
    cards = {}
    seal = sealed(SHARED / "sonogym-v34/repair/actor_seal.json")
    for f in range(5):
        for arm in ["B", "C"]:
            cards[f, arm] = read(ROOT / "models" / str(f) / arm / "complete.json")
            assert set(cards[f, arm]["fit"]).isdisjoint(
                bank.roster(f, "test") + bank.roster(f, "validation")
            )
        for c in bank.roster(f, "test"):
            ref = score.verified_arrays(
                DATA / "stage1-model-b-v17-20261211/evaluation" / f"{c}.npz",
                "reference_sha256",
            )[0]
            pred = {}
            local = {}
            for arm in ["A", "B", "C"]:
                folder = ROOT / "outputs" / str(f) / arm
                card = read(folder / (c + ".json"))
                verified(folder / (c + ".npz"), card["prediction"])
                a = arrays(folder / (c + ".npz"))
                levels = a["levels"]
                pred[arm] = metrics(f, c, a, levels)
                if arm in ["B", "C"]:
                    joint, confusion = validation_score(a, levels, c)
                    assert joint == pred[arm]["scopes"]["lumbar"]["joint"]
                    np.testing.assert_array_equal(confusion, pred[arm]["confusion"])
                local[arm] = score.evidence(a, levels, ref)[2]
            prior = arrays(BASE / "composed" / str(f) / (c + ".npz"))
            local["V441"] = score.evidence(prior, prior["incumbent_levels"], ref)[2]
            original, _ = read_map(Path(seal["maps"][c]).with_suffix(".npz"))
            local["V34"] = score.evidence(
                dict(original, xyz=original["xyz_mm"]), original["levels"][0], ref
            )[2]
            assert np.array_equal(
                arrays(ROOT / "outputs" / str(f) / "B" / (c + ".npz"))["xyz"],
                arrays(ROOT / "outputs" / str(f) / "C" / (c + ".npz"))["xyz"],
            )
            cases[c] = pred
            correct[c] = (local, ref["part"] < 3)
    ids = sorted(cases)
    rng = np.random.default_rng(61)
    g = rng.integers(44, size=(10000, 44))
    stats = {}
    deltas = {}
    unit_deltas = {}
    for arm in ["A", "B", "C"]:
        result = summary([cases[c][arm] for c in ids])
        for domain in ["lumbar", "full"]:
            values = np.array([cases[c][arm]["scopes"][domain]["joint"] for c in ids])
            den = np.array([cases[c][arm]["scopes"][domain]["den"] for c in ids])
            result[domain]["CI"] = np.quantile(
                values[g].sum(1) / den[g].sum(1), [0.025, 0.975]
            ).tolist()
        sums = {
            k: sum(cases[c][arm]["instances"][k] for c in ids)
            for k in next(iter(cases.values()))[arm]["instances"]
        }
        sums.update(
            precision50=sums["at50"] / max(1, sums["predicted"]),
            recall50=sums["at50"] / max(1, sums["reference"]),
            mean_IoU=sums["iou_sum"] / max(1, sums["reference"]),
        )
        result["instances"] = sums
        result["L5_attachment"] = np.sum(
            [cases[c][arm]["L5_attachment"] for c in ids], 0
        ).tolist()
        result["qualified_Sacrum_L5_output"] = np.sum(
            [cases[c][arm]["qualified_Sacrum_L5_output"] for c in ids], 0
        ).tolist()
        rates = np.array(
            [
                cases[c][arm]["scopes"]["lumbar"]["joint"]
                / cases[c][arm]["scopes"]["lumbar"]["den"]
                for c in ids
            ]
        )
        result["lumbar"]["distribution"] = dict(
            worst=float(rates.min()),
            median=float(np.median(rates)),
            lower_quartile=float(np.quantile(rates, 0.25)),
            weakest_quartile_mean=float(np.sort(rates)[:11].mean()),
        )
        stats[arm] = result
    for candidate, control in [
        ("A", "V441"),
        ("B", "A"),
        ("C", "A"),
        ("C", "B"),
        ("A", "V34"),
        ("B", "V34"),
        ("C", "V34"),
    ]:
        row = {}
        for scope in ["lumbar", "full"]:
            values = []
            den = []
            gain = damage = old = 0
            units = []
            for c in ids:
                local, lum = correct[c]
                mask = lum if scope == "lumbar" else np.ones_like(lum)
                a = local[candidate] & mask
                b = local[control] & mask
                gi = int((a & ~b).sum())
                di = int((b & ~a).sum())
                gain += gi
                damage += di
                old += int(b.sum())
                units.append(
                    dict(
                        anatomy=c,
                        gained=gi,
                        damaged=di,
                        old_correct=int(b.sum()),
                        new_correct=int(a.sum()),
                        den=int(mask.sum()),
                    )
                )
                values.append(int(a.sum()) - int(b.sum()))
                den.append(int(mask.sum()))
            values = np.array(values)
            den = np.array(den)
            ci = np.quantile(values[g].sum(1) / den[g].sum(1), [0.025, 0.975])
            assert gain - damage == values.sum()
            unit_deltas[candidate + " minus " + control + " " + scope] = units
            row[scope] = dict(
                gains=gain,
                damage=damage,
                net=int(values.sum()),
                retained=old - damage,
                retention=(old - damage) / max(1, old),
                difference=float(values.sum() / den.sum()),
                CI=ci.tolist(),
                macro_difference=float((values / den).mean()),
                macro_CI=np.quantile(
                    (values / den)[g].mean(1), [0.025, 0.975]
                ).tolist(),
                improved=int((values > 0).sum()),
                worse=int((values < 0).sum()),
                leave_one_out_range=[
                    min(
                        float((values.sum() - v) / (den.sum() - n))
                        for v, n in zip(values, den)
                    ),
                    max(
                        float((values.sum() - v) / (den.sum() - n))
                        for v, n in zip(values, den)
                    ),
                ],
            )
        deltas[candidate + " minus " + control] = row
    assert sum(int((x["V34"] & lum).sum()) for x, lum in correct.values()) == 23272
    assert sum(int((x["V441"] & lum).sum()) for x, lum in correct.values()) == 15553
    save(ROOT / "per_anatomy.json", cases)
    save(ROOT / "paired_per_anatomy.json", unit_deltas)
    cost = {
        arm: dict(
            parameters=cards[0, arm]["parameters"],
            fits=5,
            updates=sum(cards[f, arm]["updates"] for f in range(5)),
            seconds=sum(cards[f, arm]["seconds"] for f in range(5)),
        )
        for arm in ["B", "C"]
    }
    save(
        CODE / "aggregate.json",
        dict(
            arms=stats,
            contrasts=deltas,
            training=cost,
            bootstrap_draws=10000,
            denominators=[28138, 82788],
            anatomies=44,
        ),
    )
    with (CODE / "stages.csv").open("w") as file:
        w = csv.writer(file)
        w.writerow(
            [
                "arm",
                "domain",
                "den",
                "measured",
                "part",
                "part_side",
                "joint",
                "unnumbered",
                "missing",
                "part_error",
                "side_error",
                "wrong_level",
                "unnumbered_after_part_side",
            ]
        )
        for arm, v in stats.items():
            for domain in ["lumbar", "full"]:
                r = v[domain]["counts"]
                w.writerow(
                    [
                        arm,
                        domain,
                        *[
                            r[k]
                            for k in [
                                "den",
                                "measured",
                                "part_correct",
                                "side_correct_after_part",
                                "joint",
                                "measured_unnumbered",
                                "missing",
                                "part_error",
                                "side_error",
                                "wrong_level",
                                "unnumbered_after_part_side",
                            ]
                        ],
                    ]
                )
    stage_intervals(cases, ids, g)
    print(
        "Completed five-fold scoring",
        [(a, s["lumbar"]["counts"]["joint"]) for a, s in stats.items()],
        flush=True,
    )


def stage_intervals(cases, ids, g):
    from ..stage1_v44_1.tables import metric

    values = {}
    for arm in ["A", "B", "C"]:
        per = {}
        for c in ids:
            r = cases[c][arm]
            d = r["scopes"]["lumbar"]
            i = r["instances"]
            q = dict(
                surface=r["surface"],
                correspondence=(d["measured"], d["den"]),
                part_conditional=(d["part_correct"], d["measured"]),
                part_cumulative=(d["part_correct"], d["den"]),
                part_side_conditional=(d["side_correct_after_part"], d["part_correct"]),
                part_side_cumulative=(d["side_correct_after_part"], d["den"]),
                numbering_conditional=(r["level_correct"], r["numbered"]),
                joint=(d["joint"], d["den"]),
                instance_IoU=(i["iou_sum"], i["reference"]),
                instance_precision50=(i["at50"], i["predicted"]),
                instance_recall50=(i["at50"], i["reference"]),
                instance_precision75=(i["at75"], i["predicted"]),
                instance_recall75=(i["at75"], i["reference"]),
                qualified_Sacrum_L5=(
                    r["qualified_Sacrum_L5_output"][0],
                    r["qualified_Sacrum_L5_output"][2],
                ),
            )
            cm = np.array(r["confusion"])
            for k, name in enumerate(["TP", "SAP", "SP", "Sacrum"]):
                tp = cm[k, k]
                p = cm[:, k].sum()
                ref = cm[k].sum()
                q[name + "_precision"] = (tp, p)
                q[name + "_recall"] = (tp, ref)
                q[name + "_F1"] = (tp, p, tp, ref)
            for k, v in q.items():
                per.setdefault(k, []).append(v)
        values[arm] = {
            k: (
                float(metric(np.array(v, float).sum(0))),
                metric(np.array(v, float)[g].sum(1)),
            )
            for k, v in per.items()
        }
    with (CODE / "stage_intervals.csv").open("w") as file:
        out = csv.writer(file)
        out.writerow(["comparison", "metric", "estimate", "95_low", "95_high"])
        for arm, metrics in values.items():
            for k, (v, boot) in metrics.items():
                out.writerow([arm, k, v, *np.quantile(boot, [0.025, 0.975])])
        for a, b in [("B", "A"), ("C", "A"), ("C", "B")]:
            for k, (v, boot) in values[a].items():
                w, base = values[b][k]
                out.writerow(
                    [
                        a + " minus " + b,
                        k,
                        v - w,
                        *np.quantile(boot - base, [0.025, 0.975]),
                    ]
                )


if __name__ == "__main__":
    main()
