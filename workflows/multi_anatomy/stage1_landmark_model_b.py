"""Fit and score a small observed-point landmark detector after the observability gate."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn

from run_stage1_confirmation import file_sha256, read_json, read_jsonl, validate_seal, write_json, write_seal

from .stage1_landmark_ct import PROTOCOL
from .stage1_landmark_observability import LEVEL_CODES
from .stage1_multilane_clouds import read_cloud

B_CONFIG = {"architecture":"PointNet XYZ widths 32/48/64 with global max and mean",
            "epochs":80,"lr":.002,"weight_decay":.0001,"soft_target_sigma_mm":1.5,
            "neighborhood_mm":3.,"score_matching_mm":5.,"dropout_fraction":.06,
            "shared_translation_mm":.7}
IGNORE = -1
NONE = 0
POSITIVE = 1


def target_candidates(row, cloud, r2, cfg):
    if row["observability"] == "ANNOTATION_UNCERTAIN" or row["observability"] == "PARTIALLY_SUPPORTED":
        return IGNORE, np.empty(0,dtype=int), np.empty(0)
    if row["observability"] == "UNOBSERVED":
        return NONE, np.empty(0,dtype=int), np.empty(0)
    patch = np.array(row["patch_base_mm"])
    center = np.array(row["reference_base_mm"])
    radius = cfg["region_surface_match_mm"]
    eco = r2["xyz_mm"][r2["level"]==LEVEL_CODES[row["annotation"]["level"]]]
    eco = eco[cKDTree(patch).query(eco)[0] <= radius] if len(eco) else eco
    xyz = cloud["xyz_mm"]
    picks = np.flatnonzero(cKDTree(patch).query(xyz)[0]<=radius)
    picks = picks[cKDTree(eco).query(xyz[picks])[0]<=radius] if len(eco) else picks[:0]
    if not len(picks):
        return NONE, picks, np.empty(0)
    d = np.linalg.norm(xyz[picks]-center,axis=1)
    soft = np.exp(-.5*(d/B_CONFIG["soft_target_sigma_mm"])**2)
    return POSITIVE,picks,soft/soft.sum()


def gate(prior,study):
    config = read_json(PROTOCOL)
    obs = study/"observability.json"
    deps = study/"model_a_dependencies.json"
    validate_seal(obs)
    validate_seal(deps)
    inputs = read_json(obs)
    if inputs["review_sha256"] is None or inputs["model_a_manifest_sha256"] != file_sha256(deps):
        raise ValueError("a reviewed observability audit and matching nested Model A clouds are required")
    anatomy_manifest = read_json(deps)
    partition = anatomy_manifest["model_b_partition"]
    if partition != {k:config[k] for k in ("training","calibration","evaluation")}:
        raise ValueError("unexpected anatomy partition")
    by_role = {k:defaultdict(dict) for k in ("training","calibration")}
    supported = {k:defaultdict(set) for k in by_role}
    cache = {}
    for row in inputs["rows"]:
        anatomy,case,key = row["anatomy"],row["session"],row["landmark"]
        role = next((r for r in by_role if anatomy in partition[r]),None)
        if role is None:
            continue
        if case not in cache:
            seal = study/"actor"/case/"actor.json"
            manifest = anatomy_manifest["sessions"][case]
            if validate_seal(seal) != manifest["actor_sha256"]:
                raise ValueError("Model A seal mismatch")
            if anatomy in {c for rows in manifest["fitting_selection_and_calibration"].values() for c in rows}:
                raise ValueError("target anatomy leaks into Model A")
            cache[case] = (read_cloud(seal.parent/"A_fused.npz"),
                           read_cloud(prior/"matched/clouds"/case/"evaluator/R2_raw.npz"))
        cloud,r2 = cache[case]
        state, idx, soft = target_candidates(row,cloud,r2,config)
        by_role[role][case][key] = {"state":state,"indices":idx.tolist(),"weight":soft.tolist(),
                                   "observability":row["observability"],"reference_home_mm":row.get("reference_home_mm"),
                                   "reference_base_mm":row.get("reference_base_mm"),"public_home_mm":row["public_home_mm"],
                                   "region_radius_mm":row["annotation"]["region_radius_mm"]}
        if state==POSITIVE:
            supported[role][key].add(anatomy)
    universe=[f"{level}_{suffix}" for level in config["levels"] for suffix in config["landmark_suffixes"]]
    eligible = [k for k in universe if len(supported["training"][k])>=config["min_supported_training_anatomies"]
                and len(supported["calibration"][k])>=config["min_supported_calibration_anatomies"]]
    for role,rows in by_role.items():
        path = study/f"model_b_{role}.json"
        write_json(path,{"landmarks":eligible,"anatomies":partition[role],
                         "sessions":{c:{k:rows[c][k] for k in eligible} for c in rows}})
        write_seal(path)
    g = study/"model_b_gate.json"
    write_json(g,{"eligible":eligible,"deferred":list(sorted(set(universe)-set(eligible)))+["S1"],
                  "supported_anatomies":{r:{k:sorted(supported[r][k]) for k in universe} for r in supported},
                  "definition":"reviewed reference and observable acquired R2 and eligible nested Model A candidate",
                  "model_a_manifest_sha256":file_sha256(deps),"observability_sha256":file_sha256(obs),
                  "model_b_configuration":B_CONFIG})
    write_seal(g)
    print("Eligible:",eligible,flush=True)
    return eligible


class PointLandmarks(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(3,32),nn.ReLU(),nn.Linear(32,48),nn.ReLU(),nn.Linear(48,64),nn.ReLU())
        self.points = nn.Sequential(nn.Linear(64*3+3,48),nn.ReLU(),nn.Linear(48,n))
        self.none = nn.Sequential(nn.Linear(128,32),nn.ReLU(),nn.Linear(32,n))

    def forward(self,xyz):
        position=xyz*.01
        features=self.encoder(position)
        global_context=torch.cat((features.amax(dim=0),features.mean(dim=0)))
        local=torch.cat((position,features,global_context.expand(len(xyz),-1)),dim=1)
        return torch.cat((self.points(local), (self.none(global_context)+np.log(len(xyz)))[None]),dim=0)


def supervision_matrix(rows,names,count):
    target = np.zeros((count+1,len(names)),np.float32)
    for j,key in enumerate(names):
        r=rows[key]
        if r["state"]==POSITIVE:
            target[r["indices"],j]=r["weight"]
        elif r["state"]==NONE:
            target[-1,j]=1
    return target


def loss_for(model,xyz,targets):
    weights=targets.sum(0)
    keep=weights>0
    if not keep.any():
        return None
    values=targets[:,keep]/weights[keep]
    return -(model(xyz).log_softmax(0)[:,keep]*values).sum(0).mean()


def augmented(xyz,target,lanes,rng):
    keep=rng.random(len(xyz)) >= B_CONFIG["dropout_fraction"]
    if rng.random() < .5:
        chosen = rng.choice(np.unique(lanes))
        keep &= abs(lanes-chosen)>1
    if keep.sum() < 100:
        keep=np.ones(len(xyz),dtype=bool)
    moved=xyz[keep]+rng.uniform(-B_CONFIG["shared_translation_mm"],B_CONFIG["shared_translation_mm"],size=(1,3))
    reduced=np.r_[target[:-1][keep],target[-1:]]
    gone=(target.sum(0)>0)&(reduced.sum(0)==0)
    reduced[-1,gone]=1.
    return torch.from_numpy(moved.astype(np.float32)),torch.from_numpy(reduced)


def predict_distribution(model,xyz):
    with torch.inference_mode():
        p = model(torch.from_numpy(xyz.astype(np.float32))).softmax(0).numpy()
    tree = cKDTree(xyz)
    candidates=np.argmax(p[:-1],axis=0)
    return [(int(ix),float(p[tree.query_ball_point(xyz[ix],B_CONFIG["neighborhood_mm"]),j].sum()),float(p[-1,j]))
            for j,ix in enumerate(candidates)]


def calibration_curve(observations):
    positives=sum(int(positive) for _,_,positive,_ in observations)
    curve=[]
    for threshold in np.linspace(0,1,101):
        flags=[bool(score>=threshold and score>none) for score,none,_,_ in observations]
        matched=sum(int(flag and correct) for flag,(_,_,_,correct) in zip(flags,observations))
        accepted=sum(flags)
        denominator=accepted+positives
        curve.append({"threshold":float(threshold),"f1":2*matched/denominator if denominator else 0.,
                      "precision":matched/accepted if accepted else 0.,"accepted":accepted,
                      "matched":matched,"positives":positives})
    return curve


def fit_model(study, resume_calibration=False):
    gate_path=study/"model_b_gate.json"
    validate_seal(gate_path)
    note=read_json(gate_path)
    names=note["eligible"]
    if not names:
        print("Stop at the observability gate. No landmark class qualified.",flush=True)
        return
    cfg = read_json(PROTOCOL)
    seed=cfg["model_b_seed"]
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    data={}
    priors=defaultdict(list)
    role_digests={}
    for role in ("training","calibration"):
        path=study/f"model_b_{role}.json"
        role_digests[role]=validate_seal(path)
        manifest=read_json(path)
        if manifest["anatomies"]!=cfg[role] or manifest["landmarks"]!=names or not set(manifest["sessions"])<=set(cfg[role]):
            raise ValueError("wrong Model B fit or calibration inputs")
        items=[]
        for session,rows in manifest["sessions"].items():
            cloud=read_cloud(study/"actor"/session/"A_fused.npz")
            xyz=(cloud["xyz_mm"]-np.array(rows[names[0]]["public_home_mm"])).astype(np.float32)
            matrix=supervision_matrix(rows,names,len(xyz))
            items.append((session,xyz,matrix,cloud["lane"],rows))
            if role=="training":
                for key in names:
                    if rows[key]["state"]==POSITIVE:
                        priors[key].append(rows[key]["reference_home_mm"])
        data[role]=items
    model=PointLandmarks(len(names))
    output=study/"model_b"
    output.mkdir(exist_ok=True)
    if resume_calibration:
        history=read_json(output/"history.json")
        if len(history)!=B_CONFIG["epochs"] or not (output/"checkpoint.pt").is_file():
            raise ValueError("calibration recovery requires a complete fit history and saved checkpoint")
        selected=min(history,key=lambda row:row["calibration_anatomy_loss"])["epoch"]
    else:
        opt=torch.optim.AdamW(model.parameters(),lr=B_CONFIG["lr"],weight_decay=B_CONFIG["weight_decay"])
        best=float("inf")
        history=[]
        for epoch in range(1,B_CONFIG["epochs"]+1):
            model.train()
            values=[]
            for i in rng.permutation(len(data["training"])):
                _,xyz,targets,lanes,_=data["training"][i]
                inp,targets=augmented(xyz,targets,lanes,rng)
                opt.zero_grad()
                loss=loss_for(model,inp,targets)
                if loss is not None:
                    loss.backward()
                    opt.step()
                    values.append(float(loss))
            model.eval()
            with torch.inference_mode():
                checks=[loss_for(model,torch.from_numpy(xyz),torch.from_numpy(tgt)) for _,xyz,tgt,_,_ in data["calibration"]]
            val=float(np.mean([float(v) for v in checks if v is not None]))
            history.append({"epoch":epoch,"fit_loss":float(np.mean(values)),"calibration_anatomy_loss":val})
            if val < best:
                best=val
                selected=epoch
                torch.save(model.state_dict(),output/"checkpoint.pt")
        write_json(output/"history.json",history)
    model.load_state_dict(torch.load(output/"checkpoint.pt",weights_only=True))
    model.eval()
    observations=[]
    for _,xyz,_,_,labels in data["calibration"]:
        for key,(ix,score,none) in zip(names,predict_distribution(model,xyz)):
            r=labels[key]
            if r["state"]!=IGNORE:
                positive=r["state"]==POSITIVE
                correct=positive and np.linalg.norm(xyz[ix]-np.array(r["reference_home_mm"]))<=B_CONFIG["score_matching_mm"]
                observations.append((score,none,positive,correct))
    curve=calibration_curve(observations)
    winner=max(curve,key=lambda r:(r["f1"],r["precision"],r["threshold"]))
    head=output/"frozen.json"
    write_json(output/"calibration.json",curve)
    write_json(head,{"eligible":names,"checkpoint_sha256":file_sha256(output/"checkpoint.pt"),
                     "threshold":winner["threshold"],"operating_point":winner,"best_epoch":selected,
                     "gate_sha256":file_sha256(gate_path),"input_role_sha256":role_digests,
                     "seed":seed,"train_anatomies":cfg["training"],"selection_and_calibration":cfg["calibration"],
                     "eval_anatomies":cfg["evaluation"],"configuration":B_CONFIG,
                     "B0_training_home_medians_mm":{k:np.median(v,axis=0).tolist() for k,v in priors.items()}})
    write_seal(head)
    print("Model B frozen",winner,flush=True)


def predict(study):
    source=study/"model_a_dependencies.json"
    validate_seal(source)
    cfg=read_json(PROTOCOL)
    model_path=study/"model_b/frozen.json"
    receipt=read_json(model_path) if model_path.exists() else None
    if receipt is not None:
        validate_seal(model_path)
        if receipt["checkpoint_sha256"]!=file_sha256(model_path.parent/"checkpoint.pt"):
            raise ValueError("sealed Model B checkpoint changed")
        net=PointLandmarks(len(receipt["eligible"]))
        net.load_state_dict(torch.load(model_path.parent/"checkpoint.pt",weights_only=True))
        net.eval()
    dependencies=read_json(source)
    records={}
    for session,dep in dependencies["sessions"].items():
        if dep["anatomy"] not in cfg["evaluation"]:
            continue
        directory=study/"actor"/session
        if validate_seal(directory/"actor.json")!=dep["actor_sha256"]:
            raise ValueError("Model A provenance changed")
        public=Path(dep["inference_public"])
        home=np.array(read_jsonl(public/"frames.jsonl")[0]["calibrated_contact_robot_base_mm"])
        cloud=read_cloud(directory/"A_fused.npz")
        vertices=(cloud["xyz_mm"]-home).astype(np.float32)
        labels={f"{level}_{suffix}":{"accepted":False,"reason":"deferred by training-side observability gate"}
                for level in cfg["levels"] for suffix in cfg["landmark_suffixes"]}
        baselines={}
        if receipt is not None:
            result=predict_distribution(net,vertices)
            for name,(idx,score,none) in zip(receipt["eligible"],result):
                accepted=score>=receipt["threshold"] and score>none
                item={"accepted":accepted,"confidence":score,"none_probability":none,
                      "reason":"accepted" if accepted else "low confidence or stronger NONE probability"}
                if accepted:
                    item.update(xyz_base_mm=cloud["xyz_mm"][idx].tolist(),xyz_home_mm=vertices[idx].tolist(),
                                cloud_index=idx,frame=int(cloud["frame"][idx]),lane=int(cloud["lane"][idx]),
                                pixel_row=int(cloud["pixel_row"][idx]),pixel_col=int(cloud["pixel_col"][idx]),
                                model_a_confidence=float(cloud["score"][idx]),
                                observations=int(cloud["observations"][idx]),frames=int(cloud["frames"][idx]),lanes=int(cloud["lanes"][idx]))
                labels[name]=item
                pos=np.array(receipt["B0_training_home_medians_mm"][name])
                baselines[name]={"accepted":True,"xyz_home_mm":pos.tolist(),"xyz_base_mm":(pos+home).tolist()}
        records[session]={"anatomy":dep["anatomy"],"home_mm":home.tolist(),"B1":labels,"B0":baselines}
    out=study/"held_out_predictions.json"
    write_json(out,{"actor_only_inputs":True,"model_b_seal_sha256":file_sha256(model_path) if receipt else None,
                    "model_a_dependency_sha256":file_sha256(source),"sessions":records})
    write_seal(out)


def evaluate(prior,study):
    obs=study/"observability.json"
    pred=study/"held_out_predictions.json"
    validate_seal(obs)
    validate_seal(pred)
    config=read_json(PROTOCOL)
    calls=read_json(pred)["sessions"]
    output=[]
    oracle={}
    rows=read_json(obs)["rows"]
    by_landmark={(r["session"],r["landmark"]):r for r in rows}
    for row in rows:
        session,key=row["session"],row["landmark"]
        if session not in calls:
            continue
        if session not in oracle:
            oracle[session] = (read_cloud(study/"actor"/session/"A_fused.npz"),
                               read_cloud(prior/"matched/clouds"/session/"evaluator/R2_raw.npz"))
        cloud,r2=oracle[session]
        state,candidates,_=target_candidates(row,cloud,r2,config)
        center=row.get("reference_base_mm")
        for method in ("B0","B1"):
            call=calls[session][method].get(key,{"accepted":False,"reason":"deferred"})
            reference = row["annotation_reviewed"]
            supported=row["observability"]=="OBSERVED_SUPPORTED"
            record={"session":session,"anatomy":row["anatomy"],"method":method,"landmark":key,
                    "ref_available":reference,"oracle_observability":row["observability"],
                    "oracle_candidate_available":state==POSITIVE,"candidate_count":len(candidates),
                    "limiting_evidence":row["limiting_evidence"], "prediction":call,"error_mm":None,
                    "distance_to_uncertainty_mm":None,"wrong_level":None,"wrong_side":None,
                    "unsupported_prediction":bool(call["accepted"] and reference and not supported),
                    "matched_2mm":False,"matched_5mm":False,"matched_10mm":False,
                    "verified_observed_point":False}
            if call["accepted"] and reference:
                xyz=np.array(call["xyz_base_mm"])
                err=float(np.linalg.norm(xyz-center))
                record["error_mm"]=err
                record["distance_to_uncertainty_mm"]=max(0.,err-row["annotation"]["region_radius_mm"])
                if method=="B1":
                    ray=(r2["frame"]==call["frame"])&(r2["pixel_col"]==call["pixel_col"]) & (abs(r2["pixel_row"].astype(int)-call["pixel_row"])<=3)
                    ray_ids=set(r2["level"][ray].tolist())
                    if len(ray_ids)==1:
                        record["wrong_level"]=LEVEL_CODES[row["annotation"]["level"]] not in ray_ids
                    # Side is resolved from native CT by comparing with the opposite-side reviewed landmark.
                    want=row["annotation"]["side"]
                    opposite=by_landmark.get((session,key[:-1]+("L" if want=="R" else "R"))) if want in ("L","R") else None
                    if opposite is not None and not opposite["annotation_reviewed"]:
                        opposite=None
                    if opposite is not None:
                        d=float(np.linalg.norm(xyz-opposite["reference_base_mm"]))
                        record["wrong_side"]=(d<=5. and d<err) if d<=5. or err<=5. else None
                    side_verified = want not in ("L","R") or record["wrong_side"] is False
                    record["verified_observed_point"]=(supported and err<=5. and side_verified
                        and record["wrong_level"] is False and call["cloud_index"] in candidates)
                for d in (2,5,10):
                    record[f"matched_{d}mm"]=supported and err<=d and not record["wrong_level"] and not record["wrong_side"]
            output.append(record)
    path=study/"held_out_evaluation.json"
    gate_path = study/"model_b_gate.json"
    validate_seal(gate_path)
    eligible = read_json(gate_path)["eligible"]
    write_json(path,{"prediction_seal_sha256":file_sha256(pred),"observability_sha256":file_sha256(obs),
                     "rows":output,"summary":evaluation_summary(output, rows, eligible)})
    write_seal(path)
    with (study/"held_out_evaluation.csv").open("w", newline="") as stream:
        fields = [key for key in output[0] if key != "prediction"]
        fields.extend(["accepted", "confidence", "xyz_base_mm", "reason"])
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in output:
            writer.writerow({key: row[key] if key in row else row["prediction"].get(key) for key in fields})


def evaluation_summary(evaluation, observations, eligible):
    def summarize(records):
        reviewed = [row for row in records if row["ref_available"]]
        accepted = [row for row in reviewed if row["prediction"]["accepted"]]
        supported = [row for row in reviewed if row["oracle_observability"] == "OBSERVED_SUPPORTED"]
        errors = [row["error_mm"] for row in accepted if row in supported]
        uncertainty_errors = [row["distance_to_uncertainty_mm"] for row in accepted if row in supported]
        return {
            "intended":len(records),"reviewed":len(reviewed),"supported":len(supported),
            "oracle_available":sum(row["oracle_candidate_available"] for row in records),
            "accepted":sum(row["prediction"]["accepted"] for row in records),
            "accepted_reviewed":len(accepted),
            "unsupported_reviewed":sum(row["unsupported_prediction"] for row in accepted),
            "accepted_supported":len(errors),
            "median_conditional_error_mm":float(np.median(errors)) if errors else None,
            "p90_conditional_error_mm":float(np.percentile(errors,90)) if errors else None,
            "median_conditional_uncertainty_distance_mm":float(np.median(uncertainty_errors)) if errors else None,
            "wrong_level":sum(row["wrong_level"] is True for row in accepted),
            "unresolved_level":sum(row["wrong_level"] is None for row in accepted),
            "wrong_side":sum(row["wrong_side"] is True for row in accepted),
            "unresolved_bilateral_side":sum(row["wrong_side"] is None and not row["landmark"].endswith("_SP")
                                            for row in accepted),
            "matches":{str(d):sum(row[f"matched_{d}mm"] for row in records) for d in (2,5,10)},
            "verified_observed_point_5mm":sum(row["verified_observed_point"] for row in records),
        }

    sessions = sorted({row["session"] for row in evaluation})
    counts = {}
    for method in ("B0","B1"):
        records = [row for row in evaluation if row["method"] == method]
        counts[method] = {
            "all_intended":summarize(records),
            "eligible_classes":summarize([row for row in records if row["landmark"] in eligible]),
            "per_session":{session:summarize([row for row in records if row["session"] == session])
                           for session in sessions},
        }
    return {"observability_all_sessions":dict(Counter(row["observability"] for row in observations)),
            "observability_limit_all_sessions":dict(Counter(row["limiting_evidence"] for row in observations)),
            "eligible_classes":eligible,"metrics":counts}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["gate","fit","calibrate","predict","evaluate"])
    p.add_argument("prior",type=Path)
    p.add_argument("study",type=Path)
    a=p.parse_args()
    if a.stage in ("gate","evaluate"):
        {"gate":gate,"evaluate":evaluate}[a.stage](a.prior,a.study)
    elif a.stage in ("fit","calibrate"):
        fit_model(a.study,resume_calibration=a.stage=="calibrate")
    else:
        predict(a.study)
