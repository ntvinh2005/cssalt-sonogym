"""Execute a fixed raster through the existing guarded waypoint interface."""

from collections import Counter
from heapq import heappop, heappush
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




def staged_rotation(position, start_angle, target_angle, maximum_step_deg):
    """Interpolate in the native bounded yaw coordinate without wrapping."""
    if not 0 < maximum_step_deg <= 30:
        raise ValueError("Rotation steps must be positive and at most 30 degrees")
    delta = target_angle - start_angle
    count = max(1, int(np.ceil(abs(delta) / np.deg2rad(maximum_step_deg))))
    return [np.r_[position, angle] for angle in np.linspace(start_angle, target_angle, count + 1)[1:]]


def segment_supported(start, stop, origin, mask):
    a, b = np.asarray(start)[:2], np.asarray(stop)[:2]
    n = max(2, int(np.ceil(np.linalg.norm(b-a)*2)))
    return all(supported(a+t*(b-a), origin, mask) for t in np.linspace(0, 1, n))


def contact_detour(start, stop, origin, mask, extra):
    """Plan a bounded unsupported-cell bypass using only the posterior contact mask."""
    if not supported(start, origin, mask) or not supported(stop, origin, mask):
        return None
    source = tuple(np.rint(start[:2]).astype(int))
    target = tuple(np.rint(stop[:2]).astype(int))

    def distance(p):
        return abs(p[0]-target[0])+abs(p[1]-target[1])

    limit = distance(source)+extra
    pending = [(distance(source), 0, source)]
    shortest = {source: 0}
    parent = {}
    while pending:
        _, n, p = heappop(pending)
        if n != shortest[p]:
            continue
        if p == target:
            nodes = [target]
            while nodes[-1] != source:
                nodes.append(parent[nodes[-1]])
            nodes = [np.r_[xy, stop[2]] for xy in reversed(nodes[1:])] + [stop]
            current, route, ix = start, [], 0
            while ix < len(nodes):
                last = ix
                for j in range(ix+1, min(ix+4, len(nodes))):
                    if np.linalg.norm(nodes[j][:2]-current[:2]) <= 4 and segment_supported(current, nodes[j], origin, mask):
                        last = j
                if not segment_supported(current, nodes[last], origin, mask):
                    return None
                current = nodes[last]
                route.append(current)
                ix = last+1
            return route
        for dx, dz in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            q = (p[0]+dx, p[1]+dz)
            if n+1+distance(q) <= limit and n+1 < shortest.get(q, limit+1) and supported(q, origin, mask):
                shortest[q] = n+1
                parent[q] = p
                heappush(pending, (n+1+distance(q), n+1, q))
    return None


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
    extra = int(raster.get("recovery_extra_indices", 0))
    rotation_step = raster.get("guarded_rotation_step_deg")
    hold_transverse = raster.get("hold_transverse_orientation", False)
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
        # Once at the requested plane, maintain it during translation. Larger
        # rotations still use the existing fixed-position guarded stages.
        yaw_deadband = np.deg2rad(5) if hold_transverse else 1e-6
        rotate_in_place = rotation_step and abs(target[2] - start[2]) > yaw_deadband
        translation_target = np.r_[target[:2], start[2]] if rotation_step and (rotate_in_place or not hold_transverse) else target
        route = transit(start, translation_target)
        # The proposed motion stays inside the frozen support mask. The native
        # controller still checks every executed action and the acquired contact.
        recovery = False
        if not segment_supported(start, target, origin, mask):
            route = contact_detour(start, translation_target, origin, mask, extra) if extra else None
            if route is None:
                receipt["failure"] = "STATIC_TRANSIT_CONTACT_UNSUPPORTED"
                if extra:
                    receipt["start_outside_static_support"] = not supported(start, origin, mask)
                continue
            recovery = True
            receipt["contact_detour_waypoints"] = [p.tolist() for p in route]
        receipt["dispatch_action_index"] = len(action_rows)
        try:
            history = []
            stages = [(waypoint, False) for waypoint in route]
            if rotate_in_place:
                stages.extend((waypoint, True) for waypoint in staged_rotation(
                    target[:2], start[2], target[2], rotation_step))
            for waypoint, rotating in stages:
                if (recovery or rotating) and not segment_supported(realized(env.unwrapped), waypoint, origin, mask):
                    raise RuntimeError("waypoint command failed: realigned detour would leave contact support")
                remaining = budget - home_actions - len(action_rows)
                if remaining <= 0:
                    raise RuntimeError("ACTION_BUDGET")
                distinct_index = len(action_rows)
                try:
                    history.extend(move(env, waypoint, maximum_steps=min(raster["rotation_action_limit"] if rotating
                                                          else raster["waypoint_action_limit"], remaining),
                                        action_rows=action_rows, phase=point["direction"], frame_sequence=frame,
                                        **({"require_contact": True} if recovery or rotating else {})))
                finally:
                    for action in action_rows[distinct_index:]:
                        action.update(lane_id=lane, raster_waypoint_id=point["id"])
                        if rotation_step:
                            action["motion_stage"] = "rotation" if rotating else "translation"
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
        **({"detours_attempted": sum("contact_detour_waypoints" in r for r in receipts),
            "detours_completed": sum("contact_detour_waypoints" in r and r["valid"] for r in receipts),
            "unsupported_start_rejections": sum(r.get("start_outside_static_support", False) for r in receipts)}
           if extra else {}),
    }
