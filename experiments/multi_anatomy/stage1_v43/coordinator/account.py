"""Read completed V43 Slurm allocations and verify per-lane concurrency."""
import argparse
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
import subprocess


def allocations(lanes):
    ids = {job: lane for lane, jobs in lanes.items() for job in jobs}
    if len(ids) != sum(len(jobs) for jobs in lanes.values()):
        raise ValueError("A job ID appears in both lanes")
    fields = ("JobIDRaw", "JobName", "State", "ExitCode", "Start", "End",
              "ElapsedRaw", "AllocTRES", "TotalCPU", "MaxRSS")
    args = ["sacct", "-j", ",".join(ids), "--noheader", "--parsable2", "--format", ",".join(fields)]
    output = subprocess.check_output(args, text=True)
    cards, steps = {}, defaultdict(list)
    for line in output.splitlines():
        row = dict(zip(fields, line.split("|"), strict=True))
        job = row["JobIDRaw"]
        if job in ids:
            cards[job] = row
        else:
            steps[job.split(".")[0]].append(row)
    if set(cards) != set(ids):
        raise ValueError("Slurm did not return all V43 allocations")
    jobs, events = [], []
    for job, row in cards.items():
        resources = dict(chunk.split("=",1) for chunk in row["AllocTRES"].split(",") if "=" in chunk)
        gpu, cpu = int(resources.get("gres/gpu", 0)), int(resources.get("cpu", 0))
        seconds = int(row["ElapsedRaw"])
        start, end = row["Start"], row["End"]
        if start not in ("Unknown", "None") and end not in ("Unknown", "None"):
            t1, t2 = datetime.fromisoformat(start), datetime.fromisoformat(end)
            if t2 > t1:
                events.extend(((t1, 1, ids[job], cpu, gpu), (t2, -1, ids[job], -cpu, -gpu)))
        elif seconds:
            raise ValueError(f"Job {job} has run without a terminal timestamp")
        jobs.append(dict(job=job, lane=ids[job], name=row["JobName"], state=row["State"],
                         exit=row["ExitCode"], start=start, end=end, cpus=cpu, gpus=gpu, seconds=seconds,
                         gpu_hours=gpu*seconds/3600, cpu_hours=cpu*seconds/3600,
                         total_cpu=row["TotalCPU"],
                         peak_rss=next((step["MaxRSS"] for step in steps[job] if step["JobIDRaw"] == job+".batch"), "")))
        if gpu > 1 or cpu > 2:
            raise ValueError(f"Allocation {job} exceeds the per-lane resource cap")
    active = defaultdict(lambda: [0,0,0])
    peak = [0,0,0]
    for _, direction, lane, cpu, gpu in sorted(events):
        vec = active[lane]
        vec[0] += direction
        vec[1] += cpu
        vec[2] += gpu
        if any(x > y for x,y in zip(vec,[1,2,1],strict=True)):
            raise ValueError(f"Overlapping allocations in serial lane {lane}")
        current = [sum(x[i] for x in active.values()) for i in range(3)]
        peak = list(map(max, zip(peak,current,strict=True)))
    return dict(jobs=jobs, peak_allocations=peak[0], peak_cpus=peak[1], peak_gpus=peak[2],
                allocated_cpu_hours=sum(job["cpu_hours"] for job in jobs),
                allocated_gpu_hours=sum(job["gpu_hours"] for job in jobs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", nargs="+", required=True)
    parser.add_argument("--simulation", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = allocations({"real": args.real, "simulation": args.simulation})
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
