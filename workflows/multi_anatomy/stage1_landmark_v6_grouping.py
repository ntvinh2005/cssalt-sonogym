"""Anonymous instance clustering and permutation-invariant evaluation."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks
from scipy.spatial import cKDTree, distance
from sklearn.metrics import adjusted_rand_score


def geometric(xyz, smooth, prominence, minimum):
    # Robot X is the common public longitudinal acquisition axis in V4.
    z = xyz[:,0] - xyz[:,0].min()
    step = 2.
    ix = (z/step).astype(int)
    density = gaussian_filter1d(np.bincount(ix).astype(float),smooth/step,mode="constant")
    profile = np.r_[0.,density,0.]
    peaks = find_peaks(profile,prominence=prominence*density.max())[0]-1
    if len(peaks) == 0:
        return np.full(len(z),-1), np.zeros(len(z))
    cuts = [a+int(np.argmin(density[a:b+1])) for a,b in zip(peaks[:-1],peaks[1:])]
    labels = np.searchsorted(cuts, ix, side="right")
    support = density[ix]/density[peaks[labels]].clip(1e-6)
    enough = np.bincount(labels,minlength=len(peaks)) >= minimum
    keep = enough[labels] & (support >= .20)
    return np.where(keep,labels,-1), np.where(keep,support.clip(0,1),0)


def group(embedding, lumbar, eps, threshold, minimum):
    ids = np.flatnonzero(lumbar >= threshold)
    result = np.full(len(embedding), -1, dtype=np.int16)
    confidence = np.zeros(len(embedding),dtype=np.float32)
    if len(ids) < minimum:
        return result,confidence
    e = embedding[ids]
    tree = cKDTree(e)
    # Uniform deterministic subsampling of measured indices. Mean shift within a fixed embedding ball.
    starts = np.random.default_rng(831).choice(len(e), min(96,len(e)),replace=False)
    modes = e[starts].astype(float)
    for _ in range(5):
        hits = tree.query_ball_point(modes,eps)
        modes = np.array([e[k].mean(0) if len(k) else m for m,k in zip(modes,hits)])
    support = tree.query_ball_point(modes,eps,return_length=True)
    retained = []
    for i in np.argsort(-support, kind="stable"):
        if support[i] < minimum:
            break
        if not retained or np.linalg.norm(modes[retained]-modes[i],axis=1).min() > 1.15*eps:
            retained.append(i)
    if not retained:
        return result,confidence
    nearest = distance.cdist(e,modes[retained])
    nearest_id = nearest.argmin(1)
    best = nearest[np.arange(len(e)),nearest_id]
    if len(retained)>1:
        second = np.partition(nearest,1,axis=1)[:,1]
        distinct = (second-best)/eps
    else:
        distinct = np.ones(len(e))
    keep = (best <= eps) & (distinct >= .12)
    size = np.bincount(nearest_id[keep],minlength=len(retained))
    keep &= size[nearest_id] >= minimum
    result[ids[keep]] = nearest_id[keep]
    confidence[ids[keep]] = lumbar[ids[keep]] * (1-best[keep]/eps) * distinct[keep].clip(0,1)
    return result,confidence


def ratio(n,d):
    return float(n/d) if d else 0.


def pairs(counts):
    return (counts*(counts-1)//2).sum()


def match_instances(reference, prediction, confidence=None):
    truth_ids = np.unique(reference[reference >= 0])
    pred_ids = np.unique(prediction[prediction >= 0])
    known = (reference >= 0) | (reference == -2)
    verified = np.array([np.sum(known & (prediction==p)) for p in pred_ids], dtype=int)
    scored = pred_ids[verified>=12]
    inter = np.array([[np.sum((reference==r)&(prediction==p)) for p in scored] for r in truth_ids], dtype=int)
    inter = inter.reshape(len(truth_ids),len(scored))
    rsize = np.array([np.sum(reference==r) for r in truth_ids])
    psize = verified[verified>=12]
    iou = inter/(rsize[:,None]+psize[None,:]-inter).clip(1)
    scores={}
    accepted_matches={}
    for t in (.25,.50):
        ri,pi = linear_sum_assignment(-(iou>=t).astype(float)*(len(truth_ids)+1)-iou)
        ok = iou[ri,pi]>=t
        n = int(ok.sum())
        subset = iou[ri[ok],pi[ok]]
        scores[str(t)] = {"matches":n,"precision":ratio(n,len(scored)),"recall":ratio(n,len(truth_ids)),
                          "F1":ratio(2*n,len(truth_ids)+len(scored)), "mIoU":float(subset.mean()) if n else None,
                          "PQ":ratio(subset.sum(),.5*(len(truth_ids)+len(scored)))}
        accepted_matches[str(t)]=[{"reference":int(truth_ids[r]),"prediction":int(scored[p]),"IoU":float(iou[r,p])}
                                   for r,p in zip(ri[ok],pi[ok])]
    eligible = reference >= 0
    gt, est = reference[eligible], prediction[eligible]
    _,a = np.unique(gt,return_inverse=True)
    _,b = np.unique(est,return_inverse=True)
    pos = est >= 0
    _,two = np.unique(np.column_stack((a[pos],b[pos])),axis=0,return_counts=True)
    good = int(pairs(two))
    same_pred = int(pairs(np.bincount(b[pos])))
    same_ref = int(pairs(np.bincount(a)))
    singletons = np.where(pos,est, -np.arange(len(est))-1)
    per_cluster=[]
    for p, n in zip(pred_ids,verified):
        sel = prediction == p
        overlap = {str(r):int(np.sum(sel & (reference == r))) for r in truth_ids}
        per_cluster.append({"instance":int(p),"points":int(sel.sum()),"known":int(n), "verified_lumbar_overlap":overlap,
                            "verified_sacrum":int((sel & (reference==-2)).sum()),"unknown":int((sel & ~known).sum()),
                            "median_assignment_score":float(np.median(confidence[sel])) if confidence is not None else None})
    substantial = (inter>=12)&(inter>=.15*rsize[:,None])
    return {"scores":scores,"matches":accepted_matches,"reference_instances":len(truth_ids),"predicted_instances":len(pred_ids),
            "evaluable_predictions":len(scored),"unresolved_clusters":int((verified<12).sum()),
            "count_error_evaluable":len(scored)-len(truth_ids),"count_error_all":len(pred_ids)-len(truth_ids),
            "merge_clusters":int((substantial.sum(0)>1).sum()),"split_instances":int((substantial.sum(1)>1).sum()),
            "missed_at_050":len(truth_ids)-scores["0.5"]["matches"],"unmatched_scored_at_050":len(scored)-scores["0.5"]["matches"],
            "ARI":float(adjusted_rand_score(gt,singletons)) if len(gt)>1 else None,
            "pair_precision":ratio(good,same_pred),"pair_recall":ratio(good,same_ref),"pair_F1":ratio(2*good,same_pred+same_ref),
            "supported_points":int(eligible.sum()),"assigned_lumbar":int(pos.sum()),
            "sacrum_assigned_to_instance":int(((reference==-2)&(prediction>=0)).sum()),
            "unresolved_S1_assigned":int(((reference==-3)&(prediction>=0)).sum()),
            "unresolved_S1_points":int((reference==-3).sum()),
            "unlabelled_assigned":int(((reference==-1)&(prediction>=0)).sum()),
            "unlabelled_points":int((reference==-1).sum()),
            "unknown_assigned":int((~known&(prediction>=0)).sum()),"unknown_points":int((~known).sum()),
            "clusters":per_cluster}


def calibration_key(result):
    return result["scores"]["0.5"]["PQ"],result["scores"]["0.25"]["F1"],-result["merge_clusters"]
