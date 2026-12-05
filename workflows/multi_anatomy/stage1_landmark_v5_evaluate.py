"""Score sealed predictions on transferred and reviewed measured-point labels."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256, read_json, validate_seal, write_json, write_seal
from .stage1_landmark_v3_inputs import held_evidence
from .stage1_landmark_v5_model import CONFIG, confusion, dataset, mask_targets, metrics


def choose(probability,threshold):
    return np.where(probability.max(1)>=threshold,probability.argmax(1),-1)


def calibration(truth,probability,bins):
    keep = truth>=0
    p = probability[keep]
    y = truth[keep]
    if not len(p):
        return {"ece":None,"bins":[]}
    confidence=p.max(1)
    correct=p.argmax(1)==y
    index=np.minimum((confidence*bins).astype(int),bins-1)
    rows=[]
    for i in range(bins):
        take=index==i
        if np.any(take):
            rows.append({"bin":[i/bins,(i+1)/bins],"points":int(take.sum()),
                         "confidence":float(confidence[take].mean()),"accuracy":float(correct[take].mean())})
    return {"ece":sum(r["points"]*abs(r["confidence"]-r["accuracy"]) for r in rows)/len(p),"bins":rows}


def scored_parts(record,classes,pred):
    labels=mask_targets(record["label"],classes)
    reviewed=mask_targets(record["reviewed_part"],classes)
    dense=labels.copy()
    automatic=np.where(record["quality"]==5,labels,-1)
    review_agrees=np.where(record["quality"]==6,labels,-1)
    groups={"dense_evaluable":dense,"automatic":automatic,"reviewed_confirmed_transfer":review_agrees,
            "historical_reviewed_caps":reviewed}
    result={k:metrics(confusion(y,pred,len(classes))) for k,y in groups.items()}
    return result,groups


def clusters(xyz,indices,radius,minimum):
    if len(indices) < minimum:
        return []
    i,j = cKDTree(xyz[indices]).query_pairs(radius,output_type="ndarray").T
    graph=coo_matrix((np.ones(len(i),np.uint8),(i,j)),shape=(len(indices),len(indices)))
    _,group=connected_components(graph,directed=False)
    return [indices[group==k] for k in np.flatnonzero(np.bincount(group)>=minimum)]


def region_evaluation(xyz,pred,truth,level,side,classes,cfg):
    scores = {}
    cluster_id = np.zeros(len(xyz),dtype=np.int32)
    group_id = 0
    radius,minimum=cfg["region_radius_mm"],cfg["minimum_region_vertices"]
    for i,c in enumerate(classes):
        ground=[]
        for code in np.unique(level[truth==i]):
            for half in np.unique(side[(truth==i)&(level==code)]):
                mask=(truth==i)&(level==code)&(side==half)
                ground+=clusters(xyz,np.flatnonzero(mask),radius,minimum)
        predicted=clusters(xyz,np.flatnonzero(pred==i),radius,minimum)
        for region in predicted:
            group_id+=1
            cluster_id[region]=group_id
        valid=[r[truth[r]>=0] for r in predicted]
        comparable=[r for r in valid if len(r)>=minimum]
        a=np.zeros((len(ground),len(comparable)),float)
        overlap=np.zeros(a.shape,int)
        for g,reference in enumerate(ground):
            for j,candidate in enumerate(comparable):
                n=len(np.intersect1d(reference,candidate,assume_unique=True))
                overlap[g,j]=n
                a[g,j]=n/(len(reference)+len(candidate)-n)
        r,j=linear_sum_assignment(-(a>=cfg["region_match_iou"]).astype(float)-a*.001)
        match=int((a[r,j]>=cfg["region_match_iou"]).sum())
        well_overlapped=overlap >= np.maximum(4,np.asarray([len(g) for g in ground])[:,None]*.20)
        scores[str(c)]={"reference":len(ground),"predicted":len(predicted),"evaluable_predictions":len(comparable),
                        "unresolved_predictions":len(predicted)-len(comparable),"matches":match,
                        "precision":match/len(comparable) if comparable else None,"recall":match/len(ground) if ground else None,
                        "false_regions":len(comparable)-match,"missing_regions":len(ground)-match,
                        "fragmented_reference":int((well_overlapped.sum(1)>1).sum()),
                        "merged_predictions":int((well_overlapped.sum(0)>1).sum())}
    return scores,cluster_id


def across_anatomies(sessions):
    result={}
    for source in next(iter(sessions.values()))["metrics"]:
        groups=defaultdict(list)
        for s in sessions.values():
            groups[s["anatomy"]].append(s["metrics"][source]["confusion"])
        anatomy={a:metrics(np.sum(arms,axis=0)) for a,arms in groups.items()}
        pooled=metrics(np.sum([x["confusion"] for x in anatomy.values()],axis=0))
        macro={key:float(np.mean(vals)) if (vals:=[a[key] for a in anatomy.values() if a[key] is not None]) else None
               for key in ("macro_F1","mIoU","balanced_accuracy")}
        result[source]={"point_weighted":pooled,"anatomy_macro":macro,"per_anatomy":anatomy}
    return result


def evaluate(source,v2,out):
    validate_seal(out/"prediction_seal.json")
    data,gate,evaluation=dataset(source,out,{"evaluation"})
    sealed=read_json(out/"prediction_seal.json")
    cfg=read_json(CONFIG)
    records={}
    (out/"region_predictions").mkdir(exist_ok=True)
    for arm,metadata in sealed.items():
        receipt_path=out/"models"/arm/"frozen.json"
        if validate_seal(receipt_path)!=metadata["model_receipt_sha256"]:
            raise ValueError("Changed predictor after sealing")
        receipt=read_json(receipt_path)
        classes=receipt["classes"]
        group={}
        for session,entry in evaluation.items():
            path=out/"predictions"/f"{arm}-{session}.npz"
            if file_sha256(path)!=metadata["sessions"][session]["sha256"]:
                raise ValueError("Changed predictions after sealing")
            with np.load(path,allow_pickle=False) as z:
                store={k:z[k] for k in z.files}
            p=store["probability"]
            pred=choose(p,receipt["threshold"])
            q,targets=scored_parts(entry,classes,pred)
            before_threshold=metrics(confusion(targets["dense_evaluable"],p.argmax(1),len(classes)))
            before_threshold_caps=metrics(confusion(targets["historical_reviewed_caps"],p.argmax(1),len(classes)))
            ml=targets["dense_evaluable"]
            region,ids=region_evaluation(entry["xyz"],pred,ml,entry["level"],entry["side"],classes,cfg)
            np.save(out/"region_predictions"/f"{arm}-{session}.npy",ids)
            groups={}
            for c in (0,1):
                if c not in classes:
                    continue
                k=classes.index(c)
                for code in (27,28):
                    for s in (0,1):
                        take=(entry["label"]==c)&(entry["level"]==code)&(entry["side"]==s)
                        groups[f"{data['classes'][c]}_L{32-code}_{'LR'[s]}"]={"known":int(take.sum()),
                                                            "correct":int(np.sum(take&(pred==k)))}
            valid_qualify=np.isin(entry["quality"],[5,6])
            support_audit={}
            for quality in np.unique(entry["quality"]):
                take=entry["quality"]==quality
                support_audit[int(quality)]={"points":int(take.sum()),"assigned":int(np.sum(take&(pred>=0))),
                                           "confidence_ge_0_9":int(np.sum(take&(p.max(1)>=.9)))}
            robust={}
            for name in store:
                if name=="probability" or name.endswith("_indices"):
                    continue
                indices=store[name+"_indices"]
                new_pred=choose(store[name],receipt["threshold"])
                known=ml[indices]
                robust[name]={"points":len(indices),"exact_agreement":float(np.mean(new_pred==pred[indices])),
                              "mean_probability_delta":float(np.mean(np.abs(p[indices]-store[name]))),
                              "transformed":metrics(confusion(known,new_pred,len(classes))),
                              "matched_unperturbed":metrics(confusion(known,pred[indices],len(classes)))}
            group[session]={"anatomy":entry["entry"]["anatomy"],"metrics":q,"before_threshold_dense":before_threshold,
                            "before_threshold_caps":before_threshold_caps,
                            "classes":receipt["class_names"],"group_recall":groups,
                            "uncertainty_and_outliers":support_audit,"unknown_all":int(np.sum(pred<0)),
                            "points":len(pred),"regions":region,"robustness":robust,
                            "calibration_dense":calibration(ml,p,cfg["confidence_bins"]),
                            "unreviewed_Other_proposal_points":int(np.sum(valid_qualify&(entry["label"]==4))),
                            "unreviewed_Other_proposal_assigned":int(np.sum(valid_qualify&(entry["label"]==4)&(pred>=0)))}
        records[arm]={"receipt":receipt,"sessions":group,"pooled":across_anatomies(group)}
    old=read_json(v2/"predictions.json")
    legacy={}
    for session,entry in evaluation.items():
        pred=held_evidence(v2,old,session)["part"].argmax(1)
        y=entry["reviewed_part"]
        legacy[session]=metrics(confusion(y,pred,3))
    result={"prediction_seal_sha256":file_sha256(out/"prediction_seal.json"),
            "readiness_sha256":file_sha256(out/"readiness.json"),"arms":records,"V2_C_three_class_reviewed_caps":legacy}
    path=out/"evaluation.json"
    write_json(path,result)
    write_seal(path)
    for arm,m in records.items():
        print(arm,m["pooled"]["dense_evaluable"]["anatomy_macro"],m["pooled"]["historical_reviewed_caps"]["anatomy_macro"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("source","v2","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    evaluate(a.source,a.v2,a.out)
