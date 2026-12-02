"""Execute a sealed offline schedule with the existing SonoGym controller."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import monotonic, time
import traceback


def read_sealed(path, expected):
    payload = path.read_bytes()
    actual = hashlib.sha256(payload).hexdigest()
    if actual != expected:
        raise ValueError(f"incorrect SHA-256 for {path}")
    return json.loads(payload)


def validate_schedule(args):
    protocol = read_sealed(args.protocol, args.protocol_sha256)
    manifest = read_sealed(args.schedule, args.schedule_sha256)
    cohort = protocol[manifest["cohort"]]
    seed = manifest["seed"]
    if (manifest["configuration_sha256"] != args.protocol_sha256 or
            manifest["anatomy"] != protocol["anatomy"] or seed != cohort["seed"] or
            seed in protocol["reserved_seeds"]):
        raise ValueError("schedule does not match the frozen development configuration")
    items = manifest["waypoints"]
    if (not 0 < len(items) <= cohort["target_budget"] + cohort["control_budget"]
            or len({p["candidate_id"] for p in items}) != len(items)):
        raise ValueError("schedule has invalid budget or duplicate commands")
    if time() >= args.stop_epoch:
        raise RuntimeError("capture cannot start within the campaign deadline")
    return protocol, manifest


def staged_translation_targets(current, target, maximum_mm):
    """Translate at the current yaw before rotating at the requested location."""
    import numpy as np

    if not np.isfinite(maximum_mm) or maximum_mm <= 0:
        raise ValueError("Invalid translation staging distance")
    delta = target[:2] - current[:2]
    steps = max(1, int(np.ceil(np.linalg.norm(delta) * 1.5 / maximum_mm)))
    return [np.r_[current[:2] + delta * i / steps, current[2]] for i in range(1, steps + 1)]


def run(args, app, protocol, manifest):
    import cv2
    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    import numpy as np
    import spinal_surgery  # noqa: F401
    from isaaclab_tasks.utils import parse_env_cfg
    from stage2_sim import current_realized_pose, move_proportional_target, surface_proxy_ok, tensor_row, tracking_errors
    from robust_sweep import hold_probe
    from spinal_surgery.evaluation.two_stage_navigation.acquisition_integrity import (
        validate_actor_6dof_record, validate_waypoint_bank,
    )
    from spinal_surgery.evaluation.two_stage_navigation.contracts import ultrasound_sha256
    from spinal_surgery.evaluation.two_stage_navigation.sonoanatomy_active_scan import staged_orientation_targets
    from spinal_surgery.evaluation.two_stage_navigation.stage2_active_pilot import (
        transition_is_valid, validate_episode_horizon,
    )
    from spinal_surgery.evaluation.two_stage_navigation.ultrasound_plane_geometry import (
        rotation_columns_from_quaternion_wxyz,
    )

    motion = protocol["capture"]
    validate_episode_horizon(motion["maximum_total_action_steps"], motion["episode_length_s"])
    seed = manifest["seed"]
    destination = args.output
    destination.mkdir(exist_ok=False, parents=True)
    public, private = destination / "public", destination / "privileged"
    public.mkdir()
    private.mkdir()
    camera = destination / "camera"
    if args.record_robot:
        camera.mkdir()

    env = None
    started = monotonic()
    actions, attempted = [], []
    count, valid, last_producer = 0, 0, -1
    stop_reason = None
    camera_error = None
    stage = "initialization"
    error = None
    try:
        cfg = parse_env_cfg(motion["task"], device=args.device or "cuda:0", num_envs=1)
        cfg.seed, cfg.episode_length_s = seed, motion["episode_length_s"]
        env = gym.make(motion["task"], cfg=cfg, render_mode="rgb_array" if args.record_robot else None)
        simulator = env.unwrapped
        sensor = simulator.US_slicer
        expected_shape = tuple(motion.get("image_shape", [200, 150]))
        if (tuple(reversed(sensor.img_size)) != expected_shape or
                not np.isclose(sensor.img_res, .0005, atol=1e-10, rtol=0)):
            raise RuntimeError("Live ultrasound sampling does not match the frozen capture geometry")
        sensor.capture_snapshot_enabled = True
        sensor.capture_session_id = sensor.capture_reset_id = destination.name
        stage = "reset"
        env.reset(seed=seed)
        stage = "waypoint_validation"
        if sensor.sim_mode != "conv" or [Path(name).name for name in sensor.human_list] != [protocol["anatomy"]]:
            raise RuntimeError("unexpected simulator ultrasound mode or anatomy")
        limits = sensor.x_z_range.detach().cpu().numpy()
        targets = np.asarray([p["command"] for p in manifest["waypoints"]], dtype=float)
        if np.any(targets < limits[0]) or np.any(targets > limits[1]):
            raise ValueError("planned command exceeds the live simulator workspace")
        validate_waypoint_bank(targets, command_minimum=limits[0], command_maximum=limits[1],
                               label_resolution_mm=1.5, position_tolerance_mm=motion["coarse_position_tolerance_mm"],
                               orientation_tolerance_deg=motion["coarse_orientation_tolerance_deg"])
        if args.record_robot:
            simulator.sim.set_camera_view(eye=(1.8, -1.7, 2.2), target=(0.15, -0.3, 0.9))
        stage = "capture"
        last_producer = int(simulator.num_step)
        with (destination / "attempts.jsonl").open("x", buffering=1) as attempts, \
                (public / "frames.jsonl").open("x", buffering=1) as frames, \
                (private / "full_pose_replay.jsonl").open("x", buffering=1) as poses:
            for i, (slot, target) in enumerate(zip(manifest["waypoints"], targets)):
                if time() >= args.stop_epoch or len(actions) >= motion["maximum_total_action_steps"]:
                    stop_reason = "time or total action budget"
                    break
                marker = {"waypoint_index": i, **slot}
                attempts.write(json.dumps({**marker, "status": "attempt_started"}) + "\n")
                attempted.append(i)
                move_start = len(actions)
                current = current_realized_pose(simulator)
                if "translation_stage_mm" in motion:
                    translation = staged_translation_targets(current, target, motion["translation_stage_mm"])
                    orientation_origin = translation[-1]
                else:
                    translation, orientation_origin = [], current
                stage_targets = staged_orientation_targets(orientation_origin, target, maximum_step_rad=motion.get(
                    "orientation_stage_rad", motion["maximum_orientation_step_rad"]))
                try:
                    for goal in (*translation, *stage_targets, target):
                        remaining = motion["maximum_total_action_steps"] - len(actions)
                        if remaining <= 0:
                            raise RuntimeError("total action budget exhausted")
                        move_proportional_target(
                            env, goal, goal, maximum_steps=min(remaining, motion["maximum_steps_per_move"]),
                            maximum_position_error_mm=motion["coarse_position_tolerance_mm"],
                            maximum_orientation_error_deg=motion["coarse_orientation_tolerance_deg"],
                            ratio=tuple(motion["controller_ratio"]), trajectory_sink=actions,
                        )
                    if move_start == len(actions):
                        hold_probe(env, sensor, actions, 1)
                except TimeoutError as exc:
                    attempts.write(json.dumps({**marker, "status": "tracking_timeout", "reason": str(exc),
                                               "executed_reduced_command": current_realized_pose(simulator).tolist()}) + "\n")
                    continue
                except RuntimeError as exc:
                    stop_reason = str(exc)
                    attempts.write(json.dumps({**marker, "status": "safety_stop", "reason": stop_reason}) + "\n")
                    break
                snapshot = sensor.copy_latest_acquisition_snapshot()
                bmode = np.asarray(snapshot["clean_ultrasound"][0, :, :, 0].detach().cpu(), dtype=np.float32)
                if bmode.shape != expected_shape:
                    raise ValueError("Captured B-mode has unexpected shape")
                producer = int(snapshot["producer_sequence"])
                pose_error, angle_error = tracking_errors(simulator, target)
                contact = surface_proxy_ok(simulator) and not bool(sensor.no_collide[0].item())
                transition = transition_is_valid(actions[move_start:])
                fresh = producer > last_producer
                last_producer = max(last_producer, producer)
                usable = (contact and transition and fresh and np.all(np.isfinite(bmode)) and bmode.std() > 1e-8
                          and pose_error <= motion["coarse_position_tolerance_mm"]
                          and angle_error <= motion["coarse_orientation_tolerance_deg"])
                quaternion = tensor_row(snapshot["actor_base_to_ee_quat"])
                frame = {**marker, "session_id": destination.name, "frame_sequence": count, "seed": seed,
                         "producer_sequence": producer, "simulation_step": int(snapshot["simulation_step"]),
                         "simulation_time_s": float(snapshot["simulation_time_s"]),
                         "acquisition_id": f"{destination.name}:{snapshot['reset_id']}:{snapshot['acquisition_sequence']}",
                         "frame_sha256": ultrasound_sha256(bmode),
                         "actor_base_to_ee_position_m": tensor_row(snapshot["actor_base_to_ee_pos"]).tolist(),
                         "actor_base_to_ee_quaternion_wxyz": quaternion.tolist(),
                         "actor_base_to_ee_rotation_columns": rotation_columns_from_quaternion_wxyz(quaternion).tolist(),
                         "actor_joint_position_rad": tensor_row(snapshot["actor_joint_pos"]).tolist(),
                         "executed_reduced_command": current_realized_pose(simulator).tolist(),
                         "tracking_error_mm": pose_error, "tracking_error_deg": angle_error,
                         "contact_ok": contact, "producer_advanced": fresh, "transition_valid": transition,
                         "image_valid": bool(usable)}
                if usable:
                    validate_actor_6dof_record(frame)
                privileged = {key: frame[key] for key in ("session_id", "frame_sequence", "producer_sequence",
                                                           "acquisition_id", "frame_sha256")}
                privileged.update({
                    "human_to_ee_position_m": tensor_row(snapshot["human_to_ee_pos"]).tolist(),
                    "human_to_ee_rotation_columns": rotation_columns_from_quaternion_wxyz(
                        tensor_row(snapshot["human_to_ee_quat"])).tolist(),
                    "label_resolution_m": float(snapshot["label_resolution_m"]),
                    "image_resolution_m": float(snapshot["image_resolution_m"]),
                    "image_origin_height_m": float(snapshot["image_origin_height_m"]),
                })
                np.save(public / f"bmode_{count:03d}.npy", bmode, allow_pickle=False)
                native = np.asarray(snapshot["human_img_coords"][0].detach().cpu(), dtype=np.float32)
                np.savez_compressed(private / f"native_{count:03d}.npz", human_img_coords=native)
                frames.write(json.dumps(frame, allow_nan=False) + "\n")
                poses.write(json.dumps(privileged, allow_nan=False) + "\n")
                attempts.write(json.dumps({**marker, "status": "valid_frame" if usable else "invalid_frame",
                                           "frame_sequence": count}) + "\n")
                count += 1
                valid += int(usable)
                print(f"waypoint {i + 1}/{len(targets)}: candidate {slot['candidate_id']}, valid {usable}", flush=True)
                if args.record_robot and camera_error is None:
                    try:
                        view = np.asarray(env.render())
                        if not cv2.imwrite(str(camera / f"{count - 1:03d}.jpg"), cv2.cvtColor(view[:, :, :3], cv2.COLOR_RGB2BGR)):
                            raise RuntimeError("camera frame was not written")
                    except (AttributeError, IndexError, TypeError, ValueError, RuntimeError, cv2.error) as exc:
                        camera_error = str(exc)
        stage = "finished"
    except Exception:
        error = traceback.format_exc()
        (destination / "capture_error.log").write_text(error)
        raise
    finally:
        (destination / "capture_summary.json").write_text(json.dumps({
            "scope": "privileged offline dataset acquisition", "cohort": manifest["cohort"], "seed": seed,
            "anatomy": protocol["anatomy"], "scheduled": len(manifest["waypoints"]), "attempted": len(attempted),
            "eligible_frames": valid, "recorded_frames": count, "action_steps": len(actions),
            "stop_reason": stop_reason, "exit_stage": stage, "camera_error": camera_error,
            **({"error": error} if error else {}),
            "elapsed_seconds": monotonic() - started, "schedule_sha256": args.schedule_sha256,
            "protocol_sha256": args.protocol_sha256,
        }, indent=2) + "\n")
        if env is not None:
            env.close()
        app.close()


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("protocol", "schedule", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in ("protocol-sha256", "schedule-sha256"):
        parser.add_argument(f"--{key}", required=True)
    parser.add_argument("--stop-epoch", type=float, required=True)
    parser.add_argument("--record-robot", action="store_true")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    protocol, manifest = validate_schedule(args)
    os.environ.setdefault("WANDB_MODE", "disabled")
    run(args, AppLauncher(args).app, protocol, manifest)


if __name__ == "__main__":
    main()
