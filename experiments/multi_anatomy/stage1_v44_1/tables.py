"""Publish pooled endpoints from additive counts. Resample whole anatomies together."""
import csv
from pathlib import Path
import numpy as np

def quantities(r,e):
    a=r['scopes']['lumbar'];full=r['scopes']['full']
    cf=np.array(r['confusion']);h,n,k,m=r['surface']
    same,p,q=e['anonymous'];hit,called,available=e['l5']
    z=dict(surface=(h,n,k,m),correspondence=(a['measured'],a['den']),
        part_given_measured=(a['part_correct'],a['measured']),part_cumulative=(a['part_correct'],a['den']),
        side_after_part=(a['side_correct_after_part'],a['part_correct']),side_cumulative=(a['side_correct_after_part'],a['den']),
        side_TP_SAP=(r['side_correct'],r['lateral_support']),numbering_given_part_side=(a['joint'],a['side_correct_after_part']),
        numbering_given_numbered=(r['level_correct'],r['numbered']),numbering_cumulative=(r['level_correct'],a['den']),
        unnamed_partition_F1=(same,p,same,q),unnamed_partition_precision=(same,p),unnamed_partition_recall=(same,q),first_L5_called=(hit,called),first_L5_all=(hit,available),
        unnumbered_measured_rate=(a['measured_unnumbered'],a['measured']),joint=(a['joint'],a['den']),
        part_all_given_measured=(full['part_correct'],full['measured']),part_all_cumulative=(full['part_correct'],full['den']),
        full_correspondence=(full['measured'],full['den']),
        full_side_given_part=(full['side_correct_after_part'],full['part_correct']),
        full_side_cumulative=(full['side_correct_after_part'],full['den']),
        full_joint_given_part_side=(full['joint'],full['side_correct_after_part']),
        full_joint=(full['joint'],full['den']))
    for i,part in enumerate(('TP','SAP','SP','Sacrum')):
        tp=cf[i,i];neg=cf[:,i].sum();ref=cf[i].sum()
        z.update({part+'_P':(tp,neg),part+'_R':(tp,ref),part+'_F1':(tp,neg,tp,ref)})
    return z

def metric(a):
    p=np.divide(a[...,0],a[...,1],out=np.zeros(a.shape[:-1]),where=a[...,1]>0)
    if a.shape[-1]==2:return p
    r=np.divide(a[...,2],a[...,3],out=np.zeros(a.shape[:-1]),where=a[...,3]>0)
    return np.divide(2*p*r,p+r,out=np.zeros_like(r),where=p+r>0)

def emit(out,models,samples):
    with (out/'stage_metrics.csv').open('w') as f,(out/'paired_stages.csv').open('w') as ci:
        writer=csv.writer(f,lineterminator='\n');writer.writerow(['cohort','model','anatomies','metric','pooled','additive_counts'])
        boot=csv.writer(ci,lineterminator='\n');boot.writerow(['cohort','candidate','control','metric','pooled_difference','percentile_2.5','percentile_97.5'])
        for cohort,rows in models.items():
            stats={}
            for model,values in rows.items():
                stats[model]={}
                for name in values[0]:
                    a=np.array([x[name] for x in values],dtype=np.float64)
                    sums=a.sum(axis=0);point=float(metric(sums))
                    writer.writerow([cohort,model,len(a),name,point,'/'.join(str(int(i)) for i in sums)])
                    if cohort=='shared44':
                        stats[model][name]=(point,metric(a[samples].sum(axis=1)))
            if cohort=='shared44':
                from itertools import combinations
                for a,b in combinations(sorted(stats),2):
                    for name,(v,x) in stats[a].items():
                        w,y=stats[b][name];lo,hi=np.quantile(x-y,[.025,.975])
                        boot.writerow([cohort,a,b,name,v-w,lo,hi])
