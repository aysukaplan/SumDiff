"""
metrics.py -- per-trajectory collision metrics, kinematic (robot poses set directly,
no physics), with NO early stop: every unit of the trajectory is checked.

evaluate_trajectory(env, traj, level, resolution=0.01) -> dict

  level "waypoints": every waypoint 0..N-1 is one unit
                     (the same check as the old teleport benchmark)
  level "segments" : every segment i -> i+1 is one unit, checked densely along the
                     straight joint-space line: at most `resolution` rad per joint
                     between checked poses, both end poses included

Returned fields
  success            no colliding unit AND every waypoint strictly inside the joint limits
  collision_rate     n_colliding / n_units
  n_units, n_colliding
  max_penetration_m  deepest overlap (m) over all checked poses; 0.0 if the shapes never
                     overlap (near-contacts with a positive gap have no depth)
  joint_limit_ok     every waypoint strictly inside the joint limits (benchmark rule)
  first_colliding    index of the first colliding unit, or None
  n_poses            number of robot poses checked

Collision rules are the benchmark's: robot vs env.obs_ids, contact points counted with
env.contact_counts (the --contact_rule; every reported point if absent), plus robot
self-collision if env.self_collision is enabled.
"""
import math

import numpy as np


def _pose_check(env, q, cache):
    """(colliding, deepest overlap in m) for one robot pose; cached per exact pose."""
    key = q.tobytes()
    if key in cache:
        return cache[key]
    c, r = env.client_id, env.manipulator
    for j, v in zip(env.joints, q):
        c.resetJointState(r, j, float(v))
    c.performCollisionDetection()
    counts = getattr(env, "contact_counts", lambda distance: True)

    colliding, depth = False, 0.0
    for obs in env.obs_ids:
        for pt in c.getContactPoints(r, obs):
            d = float(pt[8])
            if d < 0:
                depth = max(depth, -d)
            if counts(d):
                colliding = True
    if getattr(env, "self_collision", False):
        for a, b in getattr(env, "self_collision_pairs", []):
            for pt in c.getClosestPoints(r, r, 0.0, a, b):
                d = float(pt[8])
                if d < 0:
                    depth = max(depth, -d)
                if counts(d):
                    colliding = True
    cache[key] = (colliding, depth)
    return colliding, depth


def evaluate_trajectory(env, traj, level, resolution=0.01):
    if level not in ("waypoints", "segments"):
        raise ValueError(f"level must be 'waypoints' or 'segments', got {level!r}")
    q = np.asarray(traj, dtype=float)
    if q.ndim != 2:
        raise ValueError(f"traj must be 2-D, got shape {q.shape}")
    if q.shape[0] == len(env.joints) and q.shape[1] != len(env.joints):
        q = q.T                                     # (7, N) -> (N, 7)
    q = np.ascontiguousarray(q)
    n_wp = len(q)

    lower = np.asarray(env.joint_lower_limits, dtype=float)
    upper = np.asarray(env.joint_upper_limits, dtype=float)
    joint_limit_ok = bool(np.all((q > lower) & (q < upper)))

    c, r = env.client_id, env.manipulator
    saved = [c.getJointState(r, j)[0] for j in env.joints]
    cache, unit_flags, max_depth = {}, [], 0.0
    try:
        if level == "waypoints":
            for i in range(n_wp):
                col, d = _pose_check(env, q[i], cache)
                unit_flags.append(col)
                max_depth = max(max_depth, d)
        else:
            for i in range(n_wp - 1):
                qa, qb = q[i], q[i + 1]
                n = max(1, int(math.ceil(np.max(np.abs(qb - qa)) / resolution)))
                seg_col = False
                for k in range(n + 1):
                    pose = qa if k == 0 else (qb if k == n else qa + (k / n) * (qb - qa))
                    col, d = _pose_check(env, pose, cache)
                    seg_col = seg_col or col
                    max_depth = max(max_depth, d)
                unit_flags.append(seg_col)
    finally:
        for j, v in zip(env.joints, saved):
            c.resetJointState(r, j, float(v))

    n_units = len(unit_flags)
    n_col = int(sum(unit_flags))
    return {
        "success": bool(n_col == 0 and joint_limit_ok),
        "collision_rate": n_col / n_units if n_units else 0.0,
        "n_units": n_units,
        "n_colliding": n_col,
        "max_penetration_m": float(max_depth),
        "joint_limit_ok": joint_limit_ok,
        "first_colliding": next((i for i, f in enumerate(unit_flags) if f), None),
        "n_poses": len(cache),
    }


# ---------------------------------------------------------------------------
# The three settings of one goal, all with the same collision check
# ---------------------------------------------------------------------------
def _no_trajectory(reason):
    return {"success": False, "collision_rate": None, "max_penetration_m": None,
            "reason": reason, "available": False}


def _dynamic(env, traj, mode):
    """Simulator benchmark (PID execution). Only success can be measured: the run stops at
    the first contact and the solid obstacles change the motion after it."""
    ok, info = env.benchmark_trajectory(np.asarray(traj), mode=mode, return_info=True, verbose=False)
    return {"success": bool(ok), "collision_rate": None, "max_penetration_m": None,
            "reason": info.get("reason"), "failed_waypoint": info.get("failed_waypoint"),
            "collision_type": info.get("collision_type"), "available": True}


def evaluate_settings(env, raw_traj, pp_traj, check_method, with_post_processing=True, resolution=0.01):
    """
    waypoints       raw diffusion trajectory, collisions only at the waypoints
    continuous_raw  raw diffusion trajectory, the whole motion
    continuous_pp   post-processed trajectory, the whole motion (if with_post_processing)

    check_method "kinematic": robot poses set directly; success, collision rate and
                              penetration depth (evaluate_trajectory)
    check_method "dynamic"  : the simulator benchmark (PID execution) -- 'waypoints' mode and
                              'continuous' mode of env.benchmark_trajectory; success only
    """
    if check_method == "kinematic":
        out = {"waypoints": dict(evaluate_trajectory(env, raw_traj, "waypoints", resolution), available=True),
               "continuous_raw": dict(evaluate_trajectory(env, raw_traj, "segments", resolution), available=True)}
        if with_post_processing:
            out["continuous_pp"] = (dict(evaluate_trajectory(env, pp_traj, "segments", resolution), available=True)
                                    if pp_traj is not None else _no_trajectory("post-processing failed"))
    elif check_method == "dynamic":
        out = {"waypoints": _dynamic(env, raw_traj, "waypoints"),
               "continuous_raw": _dynamic(env, raw_traj, "continuous")}
        if with_post_processing:
            out["continuous_pp"] = (_dynamic(env, pp_traj, "continuous")
                                    if pp_traj is not None else _no_trajectory("post-processing failed"))
    else:
        raise ValueError(f"check_method must be 'kinematic' or 'dynamic', got {check_method!r}")
    return out