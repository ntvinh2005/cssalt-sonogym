"""Execute a fixed raster through the existing guarded waypoint interface."""

from collections import Counter
import time

import numpy as np


def supported(position, origin, mask):
    x, z = np.rint(np.asarray(position)[:2]).astype(int) - origin
    return 0 <= x < len(mask) and 0 <= z < len(mask[x]) and mask[x][z] == "1"


def transit(start, stop):
    """Interpolate commanded moves in at most 6 mm increments on the native grid."""
    start, stop = np.asarray(start, dtype=float), np.asarray(stop, dtype=float)
    if np.linalg.norm(stop[:2] - start[:2]) <= 4:
        return [stop]
    n = int(np.ceil(np.linalg.norm(stop[:2] - start[:2]) / 4))
    return [np.r_[start[:2] + (stop[:2] - start[:2]) * i / n, stop[2]] for i in range(1, n + 1)]


def execute_raster(env, protocol, realized, move, record, action_rows, home_actions, deadline, receipts):
    raster = protocol["raster"]
    mask = raster["contact_mask"]
    origin = np.asarray(raster["guard_origin_xz"])
    budget = protocol["geometry"]["longitudinal_scan"]["maximum_action_steps_per_session"]
    lane_bad = Counter()
    accepted = Counter()
    planned = Counter(p["lane"] for p in raster["waypoints"])
    halted = None
    frame = 1
    current_lane = None
    for point in raster["waypoints"]:
        lane = point["lane"]
        if current_lane != lane:
            if current_lane is not None:
                print(f"lane {current_lane}: {accepted[current_lane]}/{planned[current_lane]} valid", flush=True)
            current_lane = lane
        receipt = {**point, "valid": False}
        receipts.append(receipt)
        if halted is None and deadline and time.time() >= deadline:
            halted = "ABSOLUTE_SESSION_DEADLINE"
        if halted is None and len(action_rows) + home_actions >= budget:
            halted = "ACTION_BUDGET"
        if halted:
            receipt["failure"] = halted
            continue
        if point["static_skip_reason"]:
            receipt["failure"] = point["static_skip_reason"]
            continue
        if lane_bad[lane] >= raster["lane_consecutive_failure_cap"]:
            receipt["failure"] = "LANE_CONSECUTIVE_FAILURE_CAP"
            continue
        start = realized(env.unwrapped)
        target = np.asarray(point["target"], dtype=float)
        route = transit(start, target)
        # The proposed motion stays inside the frozen support mask. The native
        # controller still checks every executed action and the acquired contact.
        deviation = target[:2] - start[:2]
        sample_count = max(2, int(np.ceil(np.linalg.norm(deviation) * 2)))
        if not all(supported(start[:2] + t * deviation, origin, mask)
                   for t in np.linspace(0, 1, sample_count)):
            receipt["failure"] = "STATIC_TRANSIT_CONTACT_UNSUPPORTED"
            continue
        receipt["dispatch_action_index"] = len(action_rows)
        try:
            history = []
            for waypoint in route:
                remaining = budget - home_actions - len(action_rows)
                if remaining <= 0:
                    raise RuntimeError("ACTION_BUDGET")
                distinct_index = len(action_rows)
                try:
                    history.extend(move(env, waypoint, maximum_steps=min(raster["waypoint_action_limit"], remaining),
                                        action_rows=action_rows, phase=point["direction"], frame_sequence=frame))
                finally:
                    for action in action_rows[distinct_index:]:
                        action.update(lane_id=lane, raster_waypoint_id=point["id"])
            state = dict(history[-1])
            receipt["achieved_workspace_pose_index"] = realized(env.unwrapped).tolist()
            receipt["tracking_position_error_mm"] = state["waypoint_position_error_mm"]
            receipt["tracking_orientation_error_deg"] = state["waypoint_orientation_error_deg"]
            if state["native_no_collide"] or not state["surface_proxy_ok"]:
                raise ValueError("CONTACT_INVALID_AT_ACQUISITION")
            state["action_steps_since_previous_frame"] = len(history)
            state["requested_action_sequence"] = [r["normalized_action"] for r in history]
            record(frame, point["direction"], np.asarray(history[0]["normalized_action"]), state, point)
        except ValueError as exc:
            receipt["failure"] = "ACQUISITION_INVALID"
            receipt["detail"] = str(exc)
            lane_bad[lane] += 1
        except RuntimeError as exc:
            detail = str(exc)
            if not (detail.startswith("waypoint command failed") or detail.startswith("scan waypoint did not converge")
                    or detail.startswith("environment ended") or detail == "ACTION_BUDGET"):
                raise
            receipt["failure"] = "MOTION_NOT_CONVERGED" if "converge" in detail else "MOTION_GUARD_OR_BUDGET"
            receipt["detail"] = detail
            receipt["achieved_workspace_pose_index"] = realized(env.unwrapped).tolist()
            lane_bad[lane] += 1
            last = action_rows[-1] if action_rows else {}
            if last.get("terminated") or last.get("truncated"):
                halted = "ENVIRONMENT_TERMINATED"
        else:
            receipt.update(valid=True, frame_sequence=frame)
            accepted[lane] += 1
            lane_bad[lane] = 0
            frame += 1
        receipt["end_action_index"] = len(action_rows)
    if current_lane is not None:
        print(f"lane {current_lane}: {accepted[current_lane]}/{planned[current_lane]} valid", flush=True)
    return {
        "planned_raster_samples": sum(planned.values()),
        "valid_raster_samples": sum(accepted.values()),
        "planned_lanes": len(planned),
        "lanes_with_observations": len(accepted),
        "completed_lanes": sum(accepted[k] == n for k, n in planned.items()),
        "lane_valid_samples": dict(accepted),
        "raster_failures": dict(Counter(r["failure"] for r in receipts if not r["valid"])),
        "capture_halted": halted,
    }
