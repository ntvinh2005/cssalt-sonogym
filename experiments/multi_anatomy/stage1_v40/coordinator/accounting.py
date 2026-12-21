"""Reconcile V40 Slurm allocations, including completed recovery chains."""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import re
import subprocess

FIELDS = (
    "JobID", "JobName", "State", "ElapsedRaw", "AllocCPUS", "AllocTRES",
    "CPUTimeRAW", "ExitCode", "Start", "End", "Partition",
)


def accounting(job_ids):
    result = subprocess.run(["sacct", "-j", ",".join(job_ids), "-X", "-P", "--format=" + ",".join(FIELDS)],
                            check=True, capture_output=True, text=True)
    records = list(csv.DictReader(result.stdout.splitlines(), delimiter="|"))
    if {r["JobID"] for r in records} != set(job_ids):
        raise ValueError("Slurm accounting did not return every requested allocation")
    return result.stdout, records


def event_totals(records):
    cpu = gpu = 0
    # Ends precede starts when dependent jobs turn over in the same recorded second.
    intervals = []
    jobs = []
    for row in records:
        if row["Start"] in ("Unknown", "None", "") or row["End"] in ("Unknown", "None", ""):
            raise ValueError(f"Allocation {row['JobID']} is not terminal")
        elapsed = int(row["ElapsedRaw"])
        ncpu = int(row["AllocCPUS"])
        n = re.search(r"(?:^|,)gres/gpu=(\d+)(?:,|$)", row["AllocTRES"])
        ngpu = int(n.group(1)) if n else 0
        cpu += int(row["CPUTimeRAW"])
        gpu += elapsed * ngpu
        start = datetime.fromisoformat(row["Start"])
        end = datetime.fromisoformat(row["End"])
        if start < end:
            intervals.extend(((start, 1, ncpu, ngpu), (end, -1, ncpu, ngpu)))
        jobs.append(dict(job_id=row["JobID"], job=row["JobName"], state=row["State"], exit_code=row["ExitCode"],
                         allocated_cpu_s=int(row["CPUTimeRAW"]), allocated_gpu_s=elapsed*ngpu,
                         wall_s=elapsed, partition=row["Partition"]))
    running_cpu = running_gpu = max_cpu = max_gpu = 0
    for _, sign, ncpu, ngpu in sorted(intervals):
        running_cpu += sign * ncpu
        running_gpu += sign * ngpu
        if min(running_cpu,running_gpu)<0:
            raise ValueError("Invalid time ordering in allocation records")
        max_cpu = max(max_cpu, running_cpu)
        max_gpu = max(max_gpu, running_gpu)
    if running_cpu or running_gpu or max_cpu > 4 or max_gpu > 2:
        raise ValueError("Intervals fail the approved project limits")
    return dict(allocations=len(records), completed=sum(r["State"]=="COMPLETED" and r["ExitCode"]=="0:0" for r in records),
                allocated_cpu_seconds=cpu, allocated_gpu_seconds=gpu, allocated_cpu_hours=cpu/3600,
                allocated_gpu_hours=gpu/3600, peak_concurrent_cpus=max_cpu, peak_concurrent_gpus=max_gpu, jobs=jobs)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    args=p.parse_args()
    raw, rows=accounting(args.jobs)
    stats=event_totals(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/"scheduler.psv").write_text(raw)
    (args.out/"resources.json").write_text(json.dumps(stats,indent=2,sort_keys=True)+"\n")
    print({key:value for key,value in stats.items() if key!="jobs"})


if __name__=="__main__":
    main()
