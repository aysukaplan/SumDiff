import random

import torch
import numpy as np
import os
import imageio 
import pybullet_data
# Limit this process to use only 20% of the A6000 (approx 9.6GB)
#torch.cuda.set_per_process_memory_fraction(0.3, 0)
torch.set_num_threads(8)
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"
import math
import time
import argparse
import pkgutil
import pybullet as p
from collections import defaultdict, OrderedDict
import time
from lib import *
from diffusion import *
from datasets.load_test_dataset import TestDataset
from autolab_core import YamlConfig
import torch as th
import random
import copy
import dataclasses
from rrt_bridge import BoundaryBridger, WaypointBridger, BridgeConfig, format_bridge_info, BenchmarkCollisionChecker
from metrics import evaluate_trajectory, evaluate_settings
import json
from diffusion.diffusion_gpu import (denoise_gradient_only_siu_gpu, denoise_gradient_noisy_gpu,
                           denoise_gradient_parallel_costs_gpu, guide_of_particles, compare_with_original)
# --- CONFIGURATION ---

SCENE_ORDER = ['tabletop', 'cubby', 'merged_cubby', 'dresser']
SCENE_LIMITS = {
    'tabletop': 600,
    'cubby': 300,
    'merged_cubby': 300,
    'dresser': 600
}

def set_reproducible_seed(seed):
    """Sets the seed for all random number generators and forces determinism."""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    th.manual_seed(seed)
    
    if th.cuda.is_available():
        th.cuda.manual_seed(seed)
        th.cuda.manual_seed_all(seed)
        
        # cuDNN reproducibility
        th.backends.cudnn.deterministic = True
        th.backends.cudnn.benchmark = False
        
        # --- THE CRITICAL CUBLAS ADDITION ---
        # Forces PyTorch to use deterministic algorithms for cuBLAS and other libraries.
        # This will throw an error if a non-deterministic algorithm is encountered 
        # instead of failing silently with noise.
        th.use_deterministic_algorithms(True)
        
        # Required for some versions of cuBLAS to be deterministic
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def get_valid_ik_solutions(env, goal_ee, start_joints, strict=False):
    """strict=False: original rules (contacts with any body, contacts present at the
    start pose excused, no joint-limit check).
    strict=True : the benchmark's rules (same check as the RRT repair): joints at least
    1e-3 rad inside the limits, no contact with any obstacle (nothing excused),
    no self-collision if enabled."""
    strict_check = BenchmarkCollisionChecker(env) if strict else None
    n_rejected_strict = 0
    robot_id = getattr(env, 'robot_id', None)
    if robot_id is None:
        for i in range(p.getNumBodies()):
            if 'panda' in p.getBodyInfo(i)[1].decode('utf-8'):
                robot_id = i
                break

    def set_joints(values):
        for j, val in enumerate(values):
            p.resetJointState(robot_id, j, val)
        p.performCollisionDetection()

    def get_contact_pairs():
        contacts = p.getContactPoints(bodyA=robot_id)
        return set((c[2], c[3], c[4]) for c in contacts if env.contact_counts(c[8]))

    set_joints(start_joints)
    allowed_contacts = get_contact_pairs()

    joint_7_samples = np.linspace(-2.8973, 2.8973, 500)
    valid_ik_list = []
    first_found_ik = None
    n_checked = 0
    n_rejected_limits = 0
    lower, upper = np.asarray(env.joint_lower_limits), np.asarray(env.joint_upper_limits)
    best_rejected = None      # (deepest new contact distance, link, body) of the least-colliding solution

    for joint_ang in joint_7_samples:
        ik_solutions = np.array(FrankaRobot.ik(goal_ee, joint_ang, 'right_gripper')).reshape((-1, 7))
        if len(ik_solutions) == 0: continue
            
        if first_found_ik is None: first_found_ik = ik_solutions[0]

        for sol in ik_solutions:
            n_checked += 1
            set_joints(sol)
            current_contacts = get_contact_pairs()
            new_contacts = current_contacts - allowed_contacts
            if new_contacts:
                pts = [c for c in p.getContactPoints(bodyA=robot_id) if (c[2], c[3], c[4]) in new_contacts]
                if pts:
                    worst = min(pts, key=lambda c: c[8])
                    if best_rejected is None or worst[8] > best_rejected[0]:
                        best_rejected = (worst[8], worst[3], worst[2])
            
            if strict_check is not None:
                if strict_check.valid(sol):
                    valid_ik_list.append(sol)
                else:
                    n_rejected_strict += 1
            elif not (np.all(sol > lower) and np.all(sol < upper)):
                n_rejected_limits += 1          # benchmark rule: strictly inside the joint limits
            elif len(new_contacts) == 0 and not (getattr(env, "self_collision", False)
                                                  and env.in_self_collision()):
                valid_ik_list.append(sol)

    set_joints(start_joints)

    if strict_check is not None:
        print(f"Strict IK filter: rejected {n_rejected_strict} IK solutions")
    elif n_rejected_limits:
        print(f"IK filter: rejected {n_rejected_limits} IK solutions at or beyond a joint limit")
    env.last_ik_report = ""
    if len(valid_ik_list) == 0:
        if best_rejected is not None:
            d, link, body = best_rejected
            env.last_ik_report = (
                f"NO collision-free IK goal ({n_checked} IK solutions checked, "
                f"{n_rejected_limits} at/beyond a joint limit) -> fallback goal used. "
                f"Least-colliding solution: deepest contact {1000 * d:+.1f} mm "
                f"({'only near-contacts (gap)' if d > 0 else 'real overlap'}), robot link {link} vs body {body}")
        else:
            env.last_ik_report = (f"NO collision-free IK goal ({n_checked} IK solutions checked"
                                  f"{', all rejected by the strict filter' if strict_check is not None else ''})"
                                  f" -> fallback goal used")
        print("[!] " + env.last_ik_report)
    if len(valid_ik_list) > 0:
        print(f"Found {len(valid_ik_list)} valid IK solutions for the goal.")
        return np.vstack(valid_ik_list)
    else:
        print("[!] No collision-free goals found. Using fallback.")
        return first_found_ik.reshape((1, 7)) if first_found_ik is not None else np.array([])


# --- HELPER: SUBTYPE INFO ---
def get_subtype_info(scene_type, scene_num):
    if scene_type in ['tabletop', 'dresser']:
        if 0 <= scene_num < 300: return "task_oriented"
        elif 300 <= scene_num < 450: return "neutral_start"
        elif 450 <= scene_num < 600: return "neutral_goal"
    elif scene_type in ['cubby', 'merged_cubby']:
        if 0 <= scene_num < 150: return "task_oriented"
        elif 150 <= scene_num < 225: return "neutral_start"
        elif 225 <= scene_num < 300: return "neutral_goal"
    return "unknown"


def run_benchmark(env, traj):
    """env.benchmark_trajectory(traj) -> (success: bool, info dict).
    info has the failure reason / waypoint when environment.py supports
    return_info (same result either way)."""
    import inspect
    if "return_info" in inspect.signature(env.benchmark_trajectory).parameters:
        ok, info = env.benchmark_trajectory(traj, return_info=True)
        return bool(ok), info
    return bool(env.benchmark_trajectory(traj)), {}


TOPK = (1, 3, 5, 10)
METRIC_SETTINGS = ("waypoints", "continuous_raw", "continuous_pp")


def metric_summary_lines(results):
    """Tables for a list of per-problem results:
    success top-k per setting (each setting's own first successful goal; k is capped at the
    number of goals the problem has), and collision rate / penetration depth of the FIRST
    goal's trajectory (post-processing failed -> the raw trajectory's values)."""
    settings = [s_ for s_ in METRIC_SETTINGS if any(s_ in r["top1"] for r in results)]
    n = len(results)
    out = [f"  Success rate (%), {n} problems" + " " * 4 + "  ".join(f"{'top-' + str(k):>7s}" for k in TOPK)]
    for name in settings:
        vals = []
        for k in TOPK:
            hits = sum(1 for r in results if r["first_success"].get(name) is not None
                       and r["first_success"][name] <= min(k, r["goals_available"]))
            vals.append(100.0 * hits / n if n else float("nan"))
        out.append(f"    {name:16s}" + " " * (len(str(n)) + 13) + "  ".join(f"{v:7.2f}" for v in vals))

    def first_goal_metric(r, name, field):
        m = r["top1"].get(name)
        if name == "continuous_pp" and (m is None or not m.get("available", True)):
            m = r["top1"].get("continuous_raw")
        return None if m is None else m.get(field)

    out.append("  First goal's trajectory: collision rate (%) | penetration depth (mm): mean, mean over colliding")
    for name in settings:
        rates = [v for v in (first_goal_metric(r, name, "collision_rate") for r in results) if v is not None]
        depths = [v for v in (first_goal_metric(r, name, "max_penetration_m") for r in results) if v is not None]
        coll = [d for rr, d in zip(rates, depths) if rr > 0]
        if not rates:
            out.append(f"    {name:16s} n/a (dynamic check: success only)")
            continue
        out.append(f"    {name:16s} {100 * sum(rates) / len(rates):7.2f} | "
                   f"{1000 * sum(depths) / len(depths):7.2f}, "
                   + (f"{1000 * sum(coll) / len(coll):7.2f}" if coll else "    n/a")
                   + f"   ({len(coll)} colliding of {len(rates)})")
    return out


def write_metric_summary(log_filename, title, results):
    lines = [f"--- {title} ---"] + metric_summary_lines(results)
    print("\n".join(lines))
    with open(log_filename, "a") as f:
        f.write("\n".join(lines) + "\n")


def describe_failure(info):
    if not info or info.get("reason") is None:
        return ""
    kind = f" ({info['collision_type']})" if info.get("collision_type") else ""
    text = f"{info['reason']}{kind} at waypoint {info.get('failed_waypoint')}"
    c = info.get("contact")
    if c:
        mm = 1000 * c["distance"]
        text += (f" | {c['robot_link']} vs {c['other']}, distance {mm:+.1f} mm "
                 f"({'GAP, no overlap' if mm > 0 else 'OVERLAP'}), at {c['position']}, "
                 f"sim step {c['sim_step']}, {c['n_points']} contact point(s)")
    return text


# --- HELPER: VIDEO PATH ---
def get_recording_path(dataset_type, scene_type, subtype, scene_num, save_dir):
    base_dir = os.path.join(save_dir, "recordings_rrtc")
    folder_path = os.path.join(base_dir, dataset_type, scene_type, subtype)
    if not os.path.exists(folder_path): os.makedirs(folder_path)
    return os.path.join(folder_path, f"video_{scene_num}.mp4")

# --- VISUALIZATION FUNCTION ---
def record_replay(env, trajectory, filename="replay.mp4", scene_type="tabletop"):
    try:
        writer = imageio.get_writer(filename, fps=24)
    except Exception as e:
        print(f"Video Error: {e}")
        return

    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    if not hasattr(env, 'floor_loaded'):
        try:
            if p.getBodyInfo(1)[1].decode('utf-8') != 'plane': p.loadURDF("plane.urdf", [0, 0, 0])
        except: p.loadURDF("plane.urdf", [0, 0, 0])
        env.floor_loaded = True

    # 1. SMART PAINTING (FIXED NAME + SIZE LOGIC)
    original_base_pos = [0, 0, 0]
    original_base_orn = [0, 0, 0, 1]

    for i in range(100): 
        try:
            name = p.getBodyInfo(i)[1].decode("utf-8")
            if 'panda' in name or 'robofin' in name:
                original_base_pos, original_base_orn = p.getBasePositionAndOrientation(i)
                for link in range(-1, p.getNumJoints(i)):
                    p.changeVisualShape(i, link, rgbaColor=[0,0,0,0])
            elif name != "plane":
                 aabb_min, aabb_max = p.getAABB(i)
                 dimensions = [aabb_max[d] - aabb_min[d] for d in range(3)]
                 max_dim = max(dimensions)
                 
                 # --- NEW LOGIC: NAME MATCHING ---
                 # If name contains furniture keywords OR is > 10cm, paint Brown
                 is_furniture = (max_dim > 0.1) or \
                                ('dresser' in name) or \
                                ('drawer' in name) or \
                                ('shelf' in name)
                 
                 for link in range(-1, p.getNumJoints(i)):
                    if is_furniture:
                        # Paint Furniture WOOD (Brown)
                        p.changeVisualShape(i, link, rgbaColor=[0.55, 0.40, 0.25, 1.0], specularColor=[0.2, 0.2, 0.2])
                    else:
                        # Paint Knobs/Obstacles Bright Green
                        p.changeVisualShape(i, link, rgbaColor=[0, 0.9, 0, 1.0], specularColor=[1,1,1])
        except: continue

    stunt_bot_id = p.loadURDF("franka_panda/panda.urdf", original_base_pos, original_base_orn, useFixedBase=True)
    stunt_joints = [0, 1, 2, 3, 4, 5, 6] 
    ee_link_index = 11

    # 2. PATH CALCULATION
    path_points = []
    original_path = trajectory.T 
    num_new_steps = original_path.shape[0] * 5
    x_old = np.linspace(0, 1, original_path.shape[0])
    x_new = np.linspace(0, 1, num_new_steps)
    new_path = np.zeros((num_new_steps, original_path.shape[1]))
    for i in range(original_path.shape[1]):
        new_path[:, i] = np.interp(x_new, x_old, original_path[:, i])

    for joints in new_path:
        for j, val in enumerate(joints):
            if j < len(stunt_joints):
                p.resetJointState(stunt_bot_id, stunt_joints[j], val)
        path_points.append(p.getLinkState(stunt_bot_id, ee_link_index)[0])

    # 3. MARKERS
    p.removeAllUserDebugItems()
    items_to_delete = [stunt_bot_id]

    s_pos = path_points[0]
    p.addUserDebugText("START", [s_pos[0], s_pos[1], s_pos[2]+0.25], [0,0,1], textSize=2.0)
    s_vis = p.createVisualShape(p.GEOM_SPHERE, radius=0.03, rgbaColor=[0, 0, 1, 1.0])
    s_id = p.createMultiBody(baseVisualShapeIndex=s_vis, basePosition=s_pos)
    items_to_delete.append(s_id)
    
    e_pos = path_points[-1]
    p.addUserDebugText("GOAL", [e_pos[0], e_pos[1], e_pos[2]+0.25], [1,0,0], textSize=2.0)
    e_vis = p.createVisualShape(p.GEOM_SPHERE, radius=0.03, rgbaColor=[1, 0, 0, 1.0])
    e_id = p.createMultiBody(baseVisualShapeIndex=e_vis, basePosition=e_pos)
    items_to_delete.append(e_id)

    dot_visual_shape = p.createVisualShape(p.GEOM_SPHERE, radius=0.003, rgbaColor=[0, 0, 0, 1.0])
    last_dot_pos = None
    dot_spacing = 0.02

    # 4. CAMERA LOGIC (DRESSER ROTATED & UP HIGH)
    # -------------------------------------------
    if 'cubby' in scene_type:
        yaw_angle = 220
        cam_dist = 1.4; pitch_angle = -15; z_offset = 0.3
        
    elif 'dresser' in scene_type:
        yaw_angle = 250   
        cam_dist = 1.5    
        pitch_angle = -35 # Looking down from above
        z_offset = 0.3    
        
    else: # Tabletop
        yaw_angle = 60
        cam_dist = 2.2; pitch_angle = -20; z_offset = 0.45

    cam_target = [original_base_pos[0], original_base_pos[1], original_base_pos[2] + z_offset]
    view_matrix = p.computeViewMatrixFromYawPitchRoll(cam_target, cam_dist, yaw_angle, pitch_angle, 0, 2)
    proj_matrix = p.computeProjectionMatrixFOV(60, 640/480, 0.1, 100)

    # 5. RECORDING LOOP
    for joints in new_path:
        for j, val in enumerate(joints):
            if j < len(stunt_joints):
                p.resetJointState(stunt_bot_id, stunt_joints[j], val)
        p.resetJointState(stunt_bot_id, 9, 0.04)
        p.resetJointState(stunt_bot_id, 10, 0.04)
        p.performCollisionDetection()

        current_ee_pos = p.getLinkState(stunt_bot_id, ee_link_index)[0]
        should_spawn = False
        if last_dot_pos is None:
            should_spawn = True
        else:
            dist = math.sqrt(sum([(a-b)**2 for a,b in zip(current_ee_pos, last_dot_pos)]))
            if dist > dot_spacing:
                should_spawn = True
        
        if should_spawn:
            dot_id = p.createMultiBody(baseVisualShapeIndex=dot_visual_shape, basePosition=current_ee_pos)
            items_to_delete.append(dot_id)
            last_dot_pos = current_ee_pos

        w, h, rgb, _, _ = p.getCameraImage(
            640, 480, 
            view_matrix, 
            proj_matrix, 
            renderer=p.ER_BULLET_HARDWARE_OPENGL, 
            shadow=1, 
            lightDirection=[-1, 1, 1]
        )
        writer.append_data(np.reshape(rgb, (h, w, 4))[:, :, :3])

    writer.close()
    
    # 6. CLEANUP
    p.removeAllUserDebugItems()
    for item_id in items_to_delete:
        p.removeBody(item_id)


# --- VISUALIZATION FUNCTION (fixed) ---
def record_replay1(env, trajectory, filename="video.mp4", scene_type="tabletop",
                   upsample_factor=5, flag_collisions=True):
    """
    Records a video replay of `trajectory` using a separate "stunt" robot body
    (kinematic, no dynamics — same as before, this is a visualization tool,
    not a physics benchmark).

    FIX: unlike the original, this version actually checks contacts between
    the stunt robot and the SAME obstacle bodies used by env.benchmark_trajectory
    (env.obs_ids), instead of calling performCollisionDetection() and
    discarding the result. Frames where a collision is detected are flagged
    both in the console log and with an on-screen "COLLISION" marker, so you
    can visually locate exactly where in the trajectory it happens.

    NOTE: this still won't perfectly reproduce benchmark_trajectory's result,
    because it's a kinematic replay (resetJointState, no forces/gravity) on a
    separate stunt body, while benchmark_trajectory drives env.manipulator
    with real dynamics via move_joints. Use this to *locate* roughly where a
    collision happens along the path, not as a substitute for the actual
    dynamics-based benchmark result.
    """
    try:
        writer = imageio.get_writer(filename, fps=24)
    except Exception as e:
        print(f"Video Error: {e}")
        return

    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    # Floor for the video only. It is removed again at the end: a floor left in
    # the simulation would change later IK / selection contact checks.
    floor_id = p.loadURDF("plane.urdf", [0, 0, 0])

    # 1. SMART PAINTING (FIXED NAME + SIZE LOGIC)
    original_base_pos = [0, 0, 0]
    original_base_orn = [0, 0, 0, 1]

    for i in range(100):
        try:
            name = p.getBodyInfo(i)[1].decode("utf-8")
            if 'panda' in name or 'robofin' in name:
                original_base_pos, original_base_orn = p.getBasePositionAndOrientation(i)
                for link in range(-1, p.getNumJoints(i)):
                    p.changeVisualShape(i, link, rgbaColor=[0, 0, 0, 0])
            elif name != "plane":
                aabb_min, aabb_max = p.getAABB(i)
                dimensions = [aabb_max[d] - aabb_min[d] for d in range(3)]
                max_dim = max(dimensions)

                is_furniture = (max_dim > 0.1) or \
                                ('dresser' in name) or \
                                ('drawer' in name) or \
                                ('shelf' in name)

                for link in range(-1, p.getNumJoints(i)):
                    if is_furniture:
                        p.changeVisualShape(i, link, rgbaColor=[0.55, 0.45, 0.35, 1.0],
                                             specularColor=[0.2, 0.2, 0.2])
                    else:
                        p.changeVisualShape(i, link, rgbaColor=[0, 0.9, 0, 1.0],
                                             specularColor=[1, 1, 1])
        except Exception:
            continue

    stunt_bot_id = p.loadURDF("franka_panda/panda.urdf", original_base_pos, original_base_orn,
                               useFixedBase=True)
    stunt_joints = [0, 1, 2, 3, 4, 5, 6]
    ee_link_index = 11

    # 2. PATH CALCULATION
    # FIX: track which upsampled indices fall exactly on original waypoints,
    # and separately track the raw per-waypoint joint-distance so large jumps
    # (like waypoint 0->1 or 49->50) aren't visually hidden by upsampling —
    # we still upsample for smooth playback, but we log/flag the true jump.
    original_path = trajectory.T
    n_orig = original_path.shape[0]
    num_new_steps = n_orig * upsample_factor
    x_old = np.linspace(0, 1, n_orig)
    x_new = np.linspace(0, 1, num_new_steps)
    new_path = np.zeros((num_new_steps, original_path.shape[1]))
    for i in range(original_path.shape[1]):
        new_path[:, i] = np.interp(x_new, x_old, original_path[:, i])

    raw_step_dist = np.linalg.norm(np.diff(original_path, axis=0), axis=1)
    large_jump_threshold = 3 * np.median(raw_step_dist)
    large_jump_indices = np.where(raw_step_dist > large_jump_threshold)[0]
    if len(large_jump_indices) > 0:
        print(f"[record_replay] Large joint-space jumps detected at waypoint "
              f"indices {large_jump_indices.tolist()} "
              f"(distances: {raw_step_dist[large_jump_indices].round(3).tolist()}, "
              f"threshold: {large_jump_threshold:.3f})")

    path_points = []
    for joints in new_path:
        for j, val in enumerate(joints):
            if j < len(stunt_joints):
                p.resetJointState(stunt_bot_id, stunt_joints[j], val)
        path_points.append(p.getLinkState(stunt_bot_id, ee_link_index)[0])

    # 3. MARKERS
    p.removeAllUserDebugItems()
    items_to_delete = [stunt_bot_id]

    s_pos = path_points[0]
    p.addUserDebugText("START", [s_pos[0], s_pos[1], s_pos[2] + 0.25], [0, 0, 1], textSize=2.0)
    s_vis = p.createVisualShape(p.GEOM_SPHERE, radius=0.03, rgbaColor=[0, 0, 1, 1.0])
    s_id = p.createMultiBody(baseVisualShapeIndex=s_vis, basePosition=s_pos)
    items_to_delete.append(s_id)

    e_pos = path_points[-1]
    p.addUserDebugText("GOAL", [e_pos[0], e_pos[1], e_pos[2] + 0.25], [1, 0, 0], textSize=2.0)
    e_vis = p.createVisualShape(p.GEOM_SPHERE, radius=0.03, rgbaColor=[1, 0, 0, 1.0])
    e_id = p.createMultiBody(baseVisualShapeIndex=e_vis, basePosition=e_pos)
    items_to_delete.append(e_id)

    dot_visual_shape = p.createVisualShape(p.GEOM_SPHERE, radius=0.003, rgbaColor=[0, 0, 0, 1.0])
    last_dot_pos = None
    dot_spacing = 0.02

    # 4. CAMERA LOGIC (DRESSER ROTATED & UP HIGH)
    if 'cubby' in scene_type:
        yaw_angle = 220
        cam_dist = 1.4
        pitch_angle = -15
        z_offset = 0.3
    elif 'dresser' in scene_type:
        yaw_angle = 250
        cam_dist = 1.5
        pitch_angle = -35
        z_offset = 0.3
    else:  # Tabletop
        yaw_angle = 60
        cam_dist = 2.2
        pitch_angle = -20
        z_offset = 0.45

    cam_target = [original_base_pos[0], original_base_pos[1], original_base_pos[2] + z_offset]
    view_matrix = p.computeViewMatrixFromYawPitchRoll(cam_target, cam_dist, yaw_angle, pitch_angle, 0, 2)
    proj_matrix = p.computeProjectionMatrixFOV(60, 640 / 480, 0.1, 100)

    # 5. RECORDING LOOP
    # FIX: actually check contacts between stunt_bot_id and env's obstacles
    # (env.obs_ids), the same set benchmark_trajectory checks against, instead
    # of calling performCollisionDetection() and discarding the result.
    collision_frame_indices = []
    obs_ids = getattr(env, 'obs_ids', [])

    for frame_idx, joints in enumerate(new_path):
        for j, val in enumerate(joints):
            if j < len(stunt_joints):
                p.resetJointState(stunt_bot_id, stunt_joints[j], val)
        p.resetJointState(stunt_bot_id, 9, 0.04)
        p.resetJointState(stunt_bot_id, 10, 0.04)
        p.performCollisionDetection()
        for obs_id in obs_ids:
            contacts = p.getContactPoints(stunt_bot_id, obs_id)
            if len(contacts) > 0:
                body_name = p.getBodyInfo(obs_id)[1].decode('utf-8')
                contact_dist = contacts[0][8]
                print(f"[frame {frame_idx}] Contact vs body {obs_id} ('{body_name}'), distance={contact_dist:.4f}")

        frame_has_collision = False
        if flag_collisions:
            for obs_id in obs_ids:
                contacts = p.getContactPoints(stunt_bot_id, obs_id)
                if len(contacts) > 0:
                    frame_has_collision = True
                    break
            if frame_has_collision:
                collision_frame_indices.append(frame_idx)

        current_ee_pos = p.getLinkState(stunt_bot_id, ee_link_index)[0]
        should_spawn = False
        if last_dot_pos is None:
            should_spawn = True
        else:
            dist = math.sqrt(sum([(a - b) ** 2 for a, b in zip(current_ee_pos, last_dot_pos)]))
            if dist > dot_spacing:
                should_spawn = True

        if should_spawn:
            dot_color = [1, 0, 0, 1.0] if frame_has_collision else [0, 0, 0, 1.0]
            dot_shape = p.createVisualShape(p.GEOM_SPHERE, radius=0.003, rgbaColor=dot_color) \
                if frame_has_collision else dot_visual_shape
            dot_id = p.createMultiBody(baseVisualShapeIndex=dot_shape, basePosition=current_ee_pos)
            items_to_delete.append(dot_id)
            last_dot_pos = current_ee_pos

        if frame_has_collision:
            p.addUserDebugText("COLLISION", [current_ee_pos[0], current_ee_pos[1], current_ee_pos[2] + 0.1],
                                [1, 0, 0], textSize=1.5, lifeTime=0.15)

        w, h, rgb, _, _ = p.getCameraImage(
            640, 480,
            view_matrix,
            proj_matrix,
            renderer=p.ER_BULLET_HARDWARE_OPENGL,
            shadow=1,
            lightDirection=[-1, 1, 1]
        )
        writer.append_data(np.reshape(rgb, (h, w, 4))[:, :, :3])

    writer.close()

    if flag_collisions:
        if collision_frame_indices:
            print(f"[record_replay] Collision detected in {len(collision_frame_indices)} "
                  f"upsampled frames (out of {num_new_steps}), first at frame "
                  f"{collision_frame_indices[0]} "
                  f"(~ original waypoint {collision_frame_indices[0] / upsample_factor:.1f}).")
        else:
            print("[record_replay] No collision detected against env.obs_ids during replay "
                  "(NOTE: this is a kinematic replay on a separate stunt body, not the same "
                  "dynamics-based check as benchmark_trajectory).")

    # 6. CLEANUP
    p.removeAllUserDebugItems()
    for item_id in items_to_delete:
        p.removeBody(item_id)
    p.removeBody(floor_id)






# --- MAIN ---
if __name__ == '__main__':
    parser = argparse.ArgumentParser(prog='Benchmarking Diffusion')
    parser.add_argument('-c', '--cfg_path', type=str, default='./benchmark/cfgs/cfg1.yaml')
    parser.add_argument('-s', '--scene_type', type=str, default='all', 
                        choices=['all', 'tabletop', 'cubby', 'merged_cubby', 'dresser'])
    parser.add_argument('-m', '--model_path', type=str, default='/home/robovoyager/aysu/SIU/models/weights_2500.pt')
    parser.add_argument('-k', '--particles', type=int, default=500, help="Number of particles")
    parser.add_argument('-ss', '--start_step', type=int, default=256, help="Starting step for gradient guidance")
    parser.add_argument('-g', '--n_goals', type=int, default=10,
                    help="Number of IK goals to diffuse toward in serial")
    parser.add_argument('--no_bridge', action='store_true',
                        help="Disable RRT-Connect boundary bridging (raw diffusion output, for ablation)")
    parser.add_argument('--bridge_time', type=float, default=3.0,
                        help="[boundary mode] Planning time budget per bridge (s), start and goal side each")
    parser.add_argument('--bridge_mode', choices=['all', 'boundary'], default='all',
                        help="'all': RRT-Connect between every pair of consecutive waypoints; "
                             "'boundary': only start->wp1 and wp48->goal")
    parser.add_argument('--repair_time', type=float, default=10.0,
                        help="[all mode] Total repair time budget per candidate (s)")
    parser.add_argument('--keep_margin', type=float, default=0.0,
                        help="[all mode] Keep a model edge only if collision-free with this clearance (m)")
    parser.add_argument('--cpu_loop', action='store_true',
                        help="Use the original numpy denoising loop instead of the GPU loop")
    parser.add_argument('--torch_noise', action='store_true',
                        help="GPU loop uses torch random numbers. Changes every trajectory compared "
                             "with the original loop for the same seed (default: numpy noise, "
                             "bit-identical to the original loop)")
    parser.add_argument('--numpy_noise', action='store_true',
                        help="(default; kept so old commands still work)")
    parser.add_argument('--repair_checks', type=int, default=100000,
                        help="[all mode] Repair budget per candidate, in collision checks "
                             "(deterministic: same seed -> same result)")
    parser.add_argument('--allow_goal_change', action='store_true',
                        help="Let the RRT repair end at a different IK solution of the goal pose "
                             "(default: always end exactly at the conditioned goal configuration)")
    parser.add_argument('--check_method', choices=['kinematic', 'dynamic'], default='kinematic',
                        help="Collision check used for ALL three evaluated settings (waypoints, continuous "
                             "raw, continuous post-processed): 'kinematic' = robot poses set directly "
                             "(success, collision rate, penetration depth); 'dynamic' = simulator "
                             "benchmark with PID execution (success only)")
    parser.add_argument('--scene_ids', type=int, nargs='+', default=None,
                        help="Run only these problems: Scene_ID column of the log "
                             "(0-based index within --scene_type), e.g. --scene_ids 12 57 301")
    parser.add_argument('--global_ids', type=int, nargs='+', default=None,
                        help="Run only these problems: Global_ID column of the log, e.g. --global_ids 1213 1258")
    parser.add_argument('--record', choices=['off', 'failures', 'all'], default='off',
                        help="Save videos of the problems that are run: 'failures' = only problems that "
                             "fail, 'all' = every problem. Recording happens after the problem is "
                             "finished and does not change any result")
    parser.add_argument('--self_collision', action='store_true',
                        help="Also check robot self-collision in the IK goal filter, candidate selection, "
                             "RRT repair and the benchmark")
    parser.add_argument('--strict_ik', action='store_true',
                        help="Filter IK goals with the benchmark's rules (joint-limit margin, no excused "
                             "start-pose contacts, obstacles only, self-collision if enabled). "
                             "Default: the original filter")
    parser.add_argument('--max_checks', type=int, default=1,
                        help="How many diffusion candidates (cheapest first) may be tried per goal. "
                             "Default 1 = only the lowest-cost candidate")
    parser.add_argument('--rrt_checks', type=int, default=10000,
                        help="[repair] Collision checks per RRT-Connect attempt (default 10000)")
    parser.add_argument('--rrt_iters', type=int, default=3000,
                        help="[repair] Iterations per RRT-Connect attempt (default 3000)")
    parser.add_argument('--rrt_step', type=float, default=0.15,
                        help="[repair] RRT-Connect extension step in joint space, rad (default 0.15; "
                             "smaller helps in narrow passages)")
    parser.add_argument('--max_skip', type=int, default=2,
                        help="[repair, all mode] Following waypoints a link may skip when the next one "
                             "cannot be reached (default 2)")
    parser.add_argument('--max_backtrack', type=int, default=3,
                        help="[repair, all mode] Accepted links that may be undone when stuck (default 3)")
    parser.add_argument('--contact_rule', choices=['reported', 'overlap'], default='overlap',
                        help="What counts as a collision, everywhere (IK filter, selection, repair, benchmark): "
                             "'reported' = every contact point PyBullet reports, incl. small gaps (original); "
                             "'overlap' = only real overlap deeper than --contact_tolerance")
    parser.add_argument('--contact_tolerance', type=float, default=0.0,
                        help="[overlap rule] Overlap (m) still allowed, e.g. 0.001 = 1 mm. Default 0")
    parser.add_argument('--guidance_on', choices=['x0', 'noisy'], default='x0',
                        help="'x0' = guidance cost on the predicted final trajectory x0_hat (the method); "
                             "'noisy' = ablation: on the noisy trajectory x_{t-1} produced by each denoising step")
    parser.add_argument('--costs', choices=['sum', 'parallel'], default='sum',
                        help="'sum' = every particle guided by the sum of all guides' costs (the method); "
                             "'parallel' = ablation: particles split into one group per guide, each group "
                             "guided by that guide's cost only")
    parser.add_argument('--cost_step', choices=['zero', 'current'], default='current',
                        help="Obstacle sizes in the guidance cost: 'zero' = real obstacles for every guide "
                             "(original, all guides identical); 'current' = each guide's expansion and "
                             "clearance for the current denoising step (from its YAML)")
    parser.add_argument('--cost_type', choices=['iv', 'configured'], default='iv',
                        help="'iv' = intersection volume for every guide (original); 'configured' = each "
                             "guide's own guidance_method from its YAML (sv guides use swept volume, "
                             "computed with the real start / goal as endpoints)")
    parser.add_argument('--progress', action='store_true',
                        help="Print one line per candidate (repair result, benchmark result). "
                             "Does not change any result")
    parser.add_argument('--max_scenes', type=int, default=0,
                        help="Run only the first N scenes of each scene type (0 = all). "
                             "For quick reproducibility checks")
    parser.add_argument('--time_budgets', action='store_true',
                        help="Use wall-clock repair budgets (--repair_time / --bridge_time) instead of "
                             "collision-check budgets. NOT reproducible: results depend on machine load")
    parser.add_argument('--check_gpu_loop', action='store_true',
                        help="On the first scene, run the original and GPU loops with the same seed "
                             "and print differences and timings")
    parser.add_argument('--timing', action='store_true',
                        help="Print the time split (model / posterior / guidance) of every diffusion run")
    parser.add_argument('--max_invalid_wp', type=int, default=12,
                        help="[all mode] Reject candidates with more waypoints in collision (-1 = no limit)")

    args = parser.parse_args() 
    if args.cpu_loop and (args.guidance_on != "x0" or args.costs != "sum"
                          or args.cost_step != "zero" or args.cost_type != "iv"):
        parser.error("--guidance_on noisy / --costs parallel need the GPU loop (remove --cpu_loop)")
    if args.costs == "parallel" and args.guidance_on != "x0":
        parser.error("--costs parallel is only implemented with --guidance_on x0")

    # 1. LOAD CONFIGS
    benchmark_cfg = YamlConfig(args.cfg_path)
    device = benchmark_cfg['model']['device'] if torch.cuda.is_available() else 'cpu'
    traj_len = benchmark_cfg['model']['traj_len']
    T = benchmark_cfg['model']['T']
    num_channels = benchmark_cfg['model']['num_channels']
    batch_size_per_guide = benchmark_cfg['guide']['batch_size_per_guide']
    guides = benchmark_cfg['guide']['guides']
    total_batch_size = int(len(guides) * batch_size_per_guide)

    # 2. SETUP DATASET & OFFSETS
    dataset = TestDataset(benchmark_cfg['dataset']['dataset_type'], d_path=benchmark_cfg['dataset']['path'])
    
    tasks = []
    global_offsets = {}
    current_offset = 0
    for s_type in SCENE_ORDER:
        global_offsets[s_type] = current_offset
        limit = dataset.data_nums.get(s_type, SCENE_LIMITS[s_type])
        if args.scene_type == 'all' or args.scene_type == s_type:
            tasks.append((s_type, limit))
        current_offset += limit

    # Optional: run only selected problems (--scene_ids / --global_ids)
    selected_problems = None
    if args.scene_ids or args.global_ids:
        selected_problems = set()
        for s_type, limit in tasks:
            for sid in (args.scene_ids or []):
                if 0 <= sid < limit:
                    selected_problems.add((s_type, sid))
        for gid in (args.global_ids or []):
            for s_type in SCENE_ORDER:
                off = global_offsets[s_type]
                lim = dataset.data_nums.get(s_type, SCENE_LIMITS[s_type])
                if off < gid <= off + lim and any(t == s_type for t, _ in tasks):
                    selected_problems.add((s_type, gid - off - 1))   # Global_ID = offset + Scene_ID + 1
        print(f"Selected problems: {sorted(selected_problems)}")
        total_tasks_to_run = len(selected_problems)
    else:
        total_tasks_to_run = sum(limit for _, limit in tasks)
    print(f"Total problems selected: {total_tasks_to_run}")

    guides_list_cfg = benchmark_cfg['guide']['guides']
    # 3. INITIALIZE MODELS & ENV
    env = RobotEnvironment(gui=benchmark_cfg['general']['gui'])
    env.collision_check_mode = "continuous"             # default mode of env.benchmark_trajectory
    env.contact_rule = args.contact_rule                 # used by every contact check (see env.contact_counts)
    env.contact_tolerance = args.contact_tolerance
    if args.self_collision:
        env.setup_self_collision()                        # selects link pairs once; own random generator
    diffuser = Diffusion(T=T, device=device)
    #model_path = "/home/robovoyager/aysu/FKMP/models/weights_3000.pt"
    model_path = os.path.abspath(args.model_path)
    if not os.path.isfile(model_path):
        # TemporalUNet would otherwise create a folder there and run with untrained weights
        raise SystemExit(f"Model weights file not found: {model_path}\n"
                         f"(given: --model_path {args.model_path}, current folder: {os.getcwd()})")
    print(f"Using model weights: {model_path}")
    denoiser = TemporalUNet(model_name=model_path, input_dim=num_channels, time_dim=32, dims=(32, 64, 128, 256, 512, 512), device=device)

    # 4. GUIDE CONFIG PRE-CALCULATION
    guide_cfgs = {
        'total_batch_size': total_batch_size,
        'clearance': np.zeros((total_batch_size, T)),
        'expansion': np.zeros((total_batch_size, T)),
        'guidance_method': np.zeros((total_batch_size,)),
        'grad_norm': np.zeros((total_batch_size,)),
        'guidance_schedule': np.zeros((total_batch_size, T)),
        'volume_trust_region': np.zeros((total_batch_size,))
    }

    for i in range(len(guides)):
        g_cfg = YamlConfig(benchmark_cfg['guide']['guide_path'] + f'cfgs/guide{guides[i]}.yaml')
        idx = slice(i * batch_size_per_guide, (i + 1) * batch_size_per_guide)
        
        guide_cfgs['clearance'][idx, :] = np.linspace(g_cfg['hyperparameters']['obstacle_clearance']['range'][0], g_cfg['hyperparameters']['obstacle_clearance']['range'][1], T)
        o_e = g_cfg['hyperparameters']['obstacle_expansion']
        for k in ['1', '2', '3']:
            s, e = o_e[f'isr{k}']
            guide_cfgs['expansion'][idx, s:e] = np.linspace(o_e[f'val{k}'][0], o_e[f'val{k}'][1], abs(e-s))
        
        guide_cfgs['guidance_method'][idx] = 1 if g_cfg['hyperparameters']['guidance_method'] == "sv" else 0
        guide_cfgs['grad_norm'][idx] = 1 if g_cfg['hyperparameters']['grad_norm'] else 0
        guide_cfgs['guidance_schedule'][idx, :] = (1.4 + np.arange(T)/T) if g_cfg['hyperparameters']['guidance_schedule']['type'] == 'varying' else g_cfg['hyperparameters']['guidance_schedule']['scale_val']
        guide_cfgs['volume_trust_region'][idx] = g_cfg['hyperparameters']['volume_trust_region']


    # 5. LOGGING SETUP
    mode_tag = (("raw" if args.no_bridge else f"rrtc-{args.bridge_mode}") + f"_{args.check_method}"
                + ("_selfcol" if args.self_collision else "")
                + (f"_overlap{args.contact_tolerance:g}" if args.contact_rule == "overlap" else "")
                + ("_guide-noisy" if args.guidance_on == "noisy" else "")
                + ("_costs-parallel" if args.costs == "parallel" else "")
                + (f"_cost-{args.cost_type}-{args.cost_step}"
                   if (args.cost_step, args.cost_type) != ("zero", "iv") else ""))
    log_filename = f"./logs/final3m10distIVgrad{args.start_step}_{args.cfg_path.split('/')[-1].split('.')[0]}_{args.scene_type}_allgoaln{args.n_goals}_{mode_tag}_{time.strftime('%Y%m%d_%H%M%S')}.txt"
    os.makedirs(os.path.dirname(log_filename), exist_ok=True)

    with open(log_filename, "w") as f:
        f.write("="*80 + "\n")
        f.write(f"YAML CONFIGURATION: {args.cfg_path}\n")
        f.write("="*80 + "\n")
        # Write the raw YAML content
        with open(args.cfg_path, 'r') as yaml_file:
            f.write(yaml_file.read())
        f.write("\n" + "="*80 + "\n")
        # Everything that decides the result besides the seed: command, all settings,
        # and an MD5 fingerprint of every code file involved. Two runs with identical
        # lines here and the same seeds must give identical results.
        import sys, hashlib
        f.write("RUN SETTINGS\n")
        f.write("command: python " + " ".join(sys.argv) + "\n")
        for k, v in sorted(vars(args).items()):
            f.write(f"  {k}: {v}\n")
        f.write("CODE FINGERPRINTS (md5)\n")
        code_files = {"main script": os.path.abspath(__file__)}
        for mod_name, mod in list(sys.modules.items()):
            path = getattr(mod, "__file__", None) or ""
            if path.endswith((".py",)) and any(key in os.path.basename(path) for key in
                                               ("guide", "environment", "rrt_bridge", "diffusion_gpu",
                                                "diffusion", "temporalunet", "load_test_dataset")):
                code_files[mod_name] = os.path.abspath(path)
        for name, path in sorted(code_files.items(), key=lambda kv: kv[1]):
            try:
                with open(path, "rb") as cf:
                    digest = hashlib.md5(cf.read()).hexdigest()
            except OSError:
                digest = "unreadable"
            f.write(f"  {digest}  {path}\n")
        f.write("=" * 80 + "\n")
        f.write(f"BENCHMARK STARTED - Mode: {args.scene_type} - {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("Global_ID | Type         | Subtype         | Result  | Scene_ID | Progress Stats\n")
        f.write("-" * 120 + "\n")

    # Per-goal metrics (one JSON object per line) -> summarize_metrics.py
    metrics_filename = log_filename.replace(".txt", "_metrics.jsonl")
    with open(metrics_filename, "w") as mf:
        mf.write(json.dumps({"type": "run", "log": log_filename,
                             "args": {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                                      for k, v in vars(args).items()}}) + "\n")

    # Stats Tracking
    stats = defaultdict(lambda: defaultdict(lambda: {'success': 0, 'total': 0}))
    global_success = 0
    global_attempts = 0
    problem_results = {}     # (scene_type, scene_num) -> results for the top-k summaries in the log

    # 6. MAIN EXECUTION LOOP
    FK_BATCH_SIZE = args.particles  # Particle count for steering
    base_seed = 42
    bridge_cfg = BridgeConfig(
        rrt_max_checks=args.rrt_checks,
        rrt_max_iters=args.rrt_iters,
        rrt_step=args.rrt_step,
        max_skip=args.max_skip,
        max_backtrack=args.max_backtrack,
        allow_goal_change=args.allow_goal_change,
        deterministic=not args.time_budgets,
        candidate_max_checks=args.repair_checks,
        bridge_max_time=args.bridge_time,
        candidate_max_time=args.repair_time,
        edge_keep_margin=args.keep_margin,
        max_invalid_waypoints=None if args.max_invalid_wp < 0 else args.max_invalid_wp,
    )
    BridgerCls = WaypointBridger if args.bridge_mode == 'all' else BoundaryBridger
    gpu_loop_checked = False

    #target_global_ids = [1137,1152,1174,1182,1194,1197] # Replace with IDs

    for scene_type, limit in tasks:
        print(f"\n--- Processing Scene Type: {scene_type} ---")
        
        if args.max_scenes > 0:
            limit = min(limit, args.max_scenes)
        for scene_num in range(limit):
            if selected_problems is not None and (scene_type, scene_num) not in selected_problems:
                continue
            # A. Calculate Global ID and Check Filter
            #g_idx_log = global_offsets[scene_type] + (scene_num + 1)
            
            #if target_global_ids and g_idx_log not in target_global_ids:
                #continue

            current_seed = base_seed + scene_num
            set_reproducible_seed(current_seed)

            if 'all_guides' in locals():
                del all_guides
            
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            
            success = False  # Use Boolean consistently
            error_attempts = 0
            attempts = 0
            subtype = get_subtype_info(scene_type, scene_num)

            while error_attempts < 3:
                if 'all_guides' in locals():
                    del all_guides
                
                import gc
                gc.collect()
                torch.cuda.empty_cache()
                try:
                    
                    # 1. Fetch data
                    env.clear_obstacles()
                    env.go_home()
                    # Same robot state for every problem (arm AND fingers); warn if the
                    # previous problem left the fingers somewhere else.
                    fingers_before = env.reset_robot()
                    if any(abs(v) > 1e-6 for v in fingers_before):
                        msg_r = (f"Scene {scene_num} - robot state carried over from the previous problem: "
                                 f"finger joints were at {np.round(fingers_before, 5).tolist()} (now reset)")
                        print(msg_r)
                        with open(log_filename, "a") as f:
                            f.write(f"Scene {scene_num}: {msg_r}\n")
                    obs_cfg, cub_cfg, cyl_cfg, n_cub, n_cyl, start_j, goal_ee = dataset.fetch_data(scene_num=scene_num, scene_type=scene_type)

                    # 2. SPAWN OBSTACLES IMMEDIATELY
                    if n_cub > 0: env.spawn_collision_cuboids(cub_cfg)
                    if n_cyl > 0: env.spawn_collision_cylinders(cyl_cfg)

                    # 3. Calculate Valid IK Goals (Environment is now populated)
                    all_goals = get_valid_ik_solutions(env, goal_ee, start_j, strict=args.strict_ik)

                    msg1 = f"Scene {scene_num} - {len(all_goals)} goal joints loaded"
                    if getattr(env, "last_ik_report", ""):
                        msg1 += " | " + env.last_ik_report
                    print(msg1)
                    with open(log_filename, "a") as f:
                        f.write(f"Scene {scene_num}: {msg1}\n")

                    # ---------------------------------------------------------
                    # 1. INITIALIZE GUIDES (One of each type for the FK batch)
                    # ---------------------------------------------------------
                    all_guides = []
                    for g_id in guides_list_cfg:
                        g_cfg = YamlConfig(benchmark_cfg['guide']['guide_path'] + f'cfgs/guide{g_id}.yaml')
                        
                        # Unified config for this specific guide across all 500 particles
                        current_guide_cfg = {
                            'total_batch_size': FK_BATCH_SIZE,
                            'clearance': np.zeros((FK_BATCH_SIZE, T)),
                            'expansion': np.zeros((FK_BATCH_SIZE, T)),
                            'guidance_method': np.zeros((FK_BATCH_SIZE,)),
                            'grad_norm': np.zeros((FK_BATCH_SIZE,)),
                            'guidance_schedule': np.zeros((FK_BATCH_SIZE, T)),
                            'volume_trust_region': np.zeros((FK_BATCH_SIZE,))
                        }

                        # Fill parameters (Vectorized for FK_BATCH_SIZE)
                        current_guide_cfg['clearance'][:, :] = np.linspace(g_cfg['hyperparameters']['obstacle_clearance']['range'][0], g_cfg['hyperparameters']['obstacle_clearance']['range'][1], T)
                        
                        o_e_cfg = g_cfg['hyperparameters']['obstacle_expansion']
                        for k in ['1', '2', '3']:
                            s, e = o_e_cfg[f'isr{k}']
                            current_guide_cfg['expansion'][:, s:e] = np.linspace(o_e_cfg[f'val{k}'][0], o_e_cfg[f'val{k}'][1], abs(e-s))
                        
                        current_guide_cfg['guidance_method'][:] = 1 if g_cfg['hyperparameters']['guidance_method'] == "sv" else 0
                        current_guide_cfg['grad_norm'][:] = 1 if g_cfg['hyperparameters']['grad_norm'] else 0
                        current_guide_cfg['guidance_schedule'][:, :] = (1.4 + np.arange(T)/T) if g_cfg['hyperparameters']['guidance_schedule']['type'] == 'varying' else g_cfg['hyperparameters']['guidance_schedule']['scale_val']
                        current_guide_cfg['volume_trust_region'][:] = g_cfg['hyperparameters']['volume_trust_region']

                        new_guide = IntersectionVolumeGuide(
                            obstacle_config=obs_cfg, 
                            device=device, 
                            guide_cfgs=copy.deepcopy(current_guide_cfg), 
                            batch_size=FK_BATCH_SIZE
                        )
                        all_guides.append(new_guide)
                        # ---------------------------------------------------------
                        # 2. IK SELECTION & SORTING
                    # ---------------------------------------------------------
                    ik_batch_size = all_goals.shape[0]
                    goal_tensor = torch.tensor(all_goals.reshape((-1, 7, 1)), device=device, dtype=torch.float32)

                    total_vols = np.zeros(ik_batch_size)
                    for guide in all_guides:
                        v = guide.cost(goal_tensor, 0, batch_size=ik_batch_size)
                        total_vols += v.sum(axis=(1, 2)).cpu().numpy()

         

                    sorted_goals = all_goals[np.argsort(total_vols)]  

                    # SERIAL MODE: try the closest goals one at a time.
                    # Every diffusion run conditions ALL particles on the same goal.
                    top_goal_joints = args.n_goals          # goals tried one after another
                    sorted_goals = sorted_goals[:top_goal_joints]

                    msg3 = (f"Scene {scene_num} {top_goal_joints} goals, "
                            f"{len(sorted_goals)} tried in serial, {FK_BATCH_SIZE} particles each")
                    print(msg3)
                    with open(log_filename, "a") as f:
                        f.write(f"Scene {scene_num}: {msg3}\n")

                    # The bridger depends only on start, obstacles and the IK set,
                    # so it is built once per scene, not once per goal.
                    if not args.no_bridge:
                        bridger = BridgerCls(
                            env, start_j,
                            goal_candidates=all_goals if args.allow_goal_change else None,
                            cfg=dataclasses.replace(bridge_cfg, seed=current_seed))

                    to_record = []          # (goal number, tag, trajectory) -- saved after the problem
                    first_success = {}      # setting -> first goal (1-based) where it succeeded
                    goals_run = 0
                    goal1_res = None        # the three settings' results for the first goal
                    for g_idx_loop, goal_j in enumerate(sorted_goals):
                        goal_dist = float(np.linalg.norm(start_j - goal_j))
                        goal_batch = np.repeat(goal_j[None, :], FK_BATCH_SIZE, axis=0)  # (500, 7), one goal

                        denoise_kwargs = dict(
                            model=denoiser,
                            guides=all_guides,
                            batch_size=FK_BATCH_SIZE,
                            traj_len=traj_len,
                            num_channels=num_channels,
                            guidance_schedule=current_guide_cfg['guidance_schedule'],
                            start=start_j,
                            goal=goal_batch,
                            start_step=args.start_step,
                        )

                        # One-time check: original loop vs GPU loop, same seed
                        if args.check_gpu_loop and not gpu_loop_checked:
                            compare_with_original(diffuser, current_seed, **denoise_kwargs)
                            gpu_loop_checked = True
                            set_reproducible_seed(current_seed)   # restore RNG state for the real run

                        start_time = time.time()
                        if args.cpu_loop:
                            trajs, total_costs = diffuser.denoise_gradient_only_siu(**denoise_kwargs)
                        else:
                            if args.costs == "parallel":
                                denoise_fn = denoise_gradient_parallel_costs_gpu
                            elif args.guidance_on == "x0":
                                denoise_fn = denoise_gradient_only_siu_gpu
                            else:
                                denoise_fn = denoise_gradient_noisy_gpu
                            trajs, total_costs = denoise_fn(
                                diffuser,
                                noise_source="torch" if args.torch_noise else "numpy",
                                verbose_timing=args.timing,
                                cost_step=args.cost_step,
                                cost_type=args.cost_type,
                                **denoise_kwargs)
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        end_time = time.time()
                        print(f"Scene {scene_num} - Diffusion (goal {g_idx_loop + 1}/{len(sorted_goals)}, "
                              f"dist {goal_dist:.3f}) in {end_time - start_time:.2f}s")

                        trajs_np = trajs.cpu().numpy() if torch.is_tensor(trajs) else trajs
                        costs_np = total_costs.cpu().numpy() if torch.is_tensor(total_costs) else total_costs

                        _, unique_idx = np.unique(trajs_np.reshape(len(trajs_np), -1), axis=0, return_index=True)
                        order = unique_idx[np.argsort(costs_np[unique_idx])]      # unique, cheapest first

                        goals_run = g_idx_loop + 1
                        raw_idx = int(order[0])                    # lowest-cost candidate
                        raw_traj = trajs_np[raw_idx]

                        # --- post-processing (planner side, nothing is executed): repair candidates
                        #     in cost order, up to --max_checks, until one repair succeeds ---
                        pp_traj, pp_idx, bridge_info = None, None, None
                        pp_stage = "disabled" if args.no_bridge else None
                        sel_t0 = time.time()
                        if not args.no_bridge:
                            stage_counts = defaultdict(int)
                            n_tried = 0
                            reject_detail = None
                            for idx in order[:args.max_checks]:
                                n_tried += 1
                                repaired, info = bridger.repair(trajs_np[idx])
                                if pp_stage is None:
                                    pp_stage = info['stage']      # repair result of the lowest-cost candidate
                                if info.get('detail') and reject_detail is None:
                                    reject_detail = info['detail']
                                if args.progress:
                                    print(f"    candidate {idx}: {format_bridge_info(info)}", flush=True)
                                if repaired is not None:
                                    pp_traj, pp_idx, bridge_info = repaired, int(idx), info
                                    break
                                stage_counts[info['stage']] += 1
                                if info['stage'] == 'start_in_collision':
                                    break       # no candidate can be repaired
                            rejections = ", ".join(f"{k} {v}" for k, v in sorted(stage_counts.items())) or "none"
                            msg_b = (f"Goal {g_idx_loop + 1}: post-processing "
                                     f"{'OK' if pp_traj is not None else 'FAILED'} ({n_tried} candidate(s) tried, "
                                     f"rejections [{rejections}], {time.time() - sel_t0:.1f}s)"
                                     f"{' | ' + reject_detail if (reject_detail and pp_traj is None) else ''}")
                            print(msg_b)
                            with open(log_filename, "a") as f:
                                f.write(f"Scene {scene_num}: {msg_b}\n")
                                if bridge_info is not None:
                                    f.write(f"Scene {scene_num}: {format_bridge_info(bridge_info)}\n")
                            if bridge_info is not None:
                                print(format_bridge_info(bridge_info))

                        # --- the three settings, all with the same collision check (--check_method) ---
                        res = evaluate_settings(env, raw_traj, pp_traj, args.check_method,
                                                with_post_processing=not args.no_bridge)
                        if g_idx_loop == 0:
                            goal1_res = res
                        method_key = "continuous_raw" if args.no_bridge else "continuous_pp"
                        goal_success = bool(res[method_key]["success"])
                        success = success or goal_success          # problem level: any goal succeeded
                        for name, r in res.items():                 # each setting's own first success
                            if r["success"] and name not in first_success:
                                first_success[name] = g_idx_loop + 1

                        def _fmt(r):
                            if r.get("collision_rate") is None:
                                return ("OK" if r["success"] else "FAIL") + \
                                       (f" ({r['reason']})" if (r.get("reason") and not r["success"]) else "")
                            return (f"{'OK' if r['success'] else 'FAIL'} rate {100 * r['collision_rate']:.1f}% "
                                    f"depth {1000 * r['max_penetration_m']:.1f}mm")
                        msg_m = (f"Goal {g_idx_loop + 1}/{len(sorted_goals)} (dist {goal_dist:.3f}) "
                                 f"[{args.check_method}] " + " | ".join(f"{n} {_fmt(r)}" for n, r in res.items()))
                        print(msg_m)
                        with open(log_filename, "a") as f:
                            f.write(f"Scene {scene_num}: {msg_m}\n")

                        method_idx = raw_idx if args.no_bridge else pp_idx
                        if goal_success:
                            method_traj = raw_traj if args.no_bridge else pp_traj
                            diffs = np.linalg.norm(np.diff(method_traj, axis=1), axis=0)
                            # print("Per-step joint distance:", np.round(diffs, 4))
                            msg = (f"SUCCESS ({method_key}) | goal {g_idx_loop + 1}/{len(sorted_goals)} "
                                   f"(dist {goal_dist:.3f}) | cost {costs_np[method_idx]:.6f}")
                            if args.costs == "parallel":
                                g_win = guide_of_particles(FK_BATCH_SIZE, len(all_guides))[method_idx]
                                msg += f" | guided by guide {guides_list_cfg[g_win]} (group {g_win})"
                            print(msg)
                            with open(log_filename, "a") as f:
                                f.write(f"Scene {scene_num}: {msg}\n")

                        if args.record != 'off':               # videos are made after the problem
                            tag = "success" if goal_success else "failed"
                            to_record.append((g_idx_loop + 1, f"raw_{tag}", raw_traj))
                            if pp_traj is not None:
                                to_record.append((g_idx_loop + 1, f"postprocessed_{tag}", pp_traj))

                        record = {"type": "goal", "scene_type": scene_type, "subtype": subtype,
                                  "scene_num": int(scene_num),
                                  "global_id": int(global_offsets[scene_type] + scene_num + 1),
                                  "attempt": int(error_attempts), "goal": int(g_idx_loop + 1),
                                  "goals_available": int(len(sorted_goals)), "goal_dist": goal_dist,
                                  "check_method": args.check_method,
                                  "candidate": raw_idx, "cost": float(costs_np[raw_idx]),
                                  "pp_candidate": pp_idx, "pp_stage": pp_stage}
                        record.update(res)
                        with open(metrics_filename, "a") as mf:
                            mf.write(json.dumps(record) + "\n")

                        # stop only when every setting has succeeded at some goal
                        # (each setting's top-k is counted separately from its own first success)
                        if all(name in first_success for name in res):
                            break

                    with open(metrics_filename, "a") as mf:
                        mf.write(json.dumps({
                            "type": "problem", "scene_type": scene_type, "subtype": subtype,
                            "scene_num": int(scene_num),
                            "global_id": int(global_offsets[scene_type] + scene_num + 1),
                            "attempt": int(error_attempts), "goals_run": int(goals_run),
                            "goals_available": int(len(sorted_goals)), "check_method": args.check_method,
                            "first_success": first_success, "method_success": bool(success),
                        }) + "\n")
                    problem_results[(scene_type, scene_num)] = {
                        "scene_type": scene_type, "subtype": subtype,
                        "first_success": dict(first_success), "goals_available": int(len(sorted_goals)),
                        "top1": {name: {"collision_rate": r_.get("collision_rate"),
                                        "max_penetration_m": r_.get("max_penetration_m"),
                                        "available": r_.get("available", True)}
                                 for name, r_ in (goal1_res or {}).items()},
                    }

                    # Videos are made only now, after every goal of this problem is done,
                    # so recording cannot change this problem's result.
                    if args.record == 'all' or (args.record == 'failures' and not success):
                        save_dir = benchmark_cfg['general']['save_dir']
                        ds_type = benchmark_cfg['dataset']['dataset_type']
                        for r_i, (k, tag, rec_traj) in enumerate(to_record, start=1):
                            path = get_recording_path(ds_type, scene_type, subtype, scene_num, save_dir)
                            path = path.replace(".mp4", f"_goal{k}_{tag}.mp4")
                            print(f"Recording {r_i}/{len(to_record)} ({np.asarray(rec_traj).shape[-1]} waypoints): "
                                  f"{path}", flush=True)
                            record_replay1(env, np.asarray(rec_traj), path, scene_type=scene_type)
                            with open(log_filename, "a") as f:
                                f.write(f"Scene {scene_num}: recorded {path}\n")

                    break  # leave the retry while-loop after all goals (success or failure)

    
                except RuntimeError as e:
                    if "res[i].defined()" in str(e):
                        msg1 = f"Scene {scene_num} - CAUGHT PYTORCH BUG. Retrying..."
                        print(msg1)
                        with open(log_filename, "a") as f: f.write(f"Scene {scene_num}: {msg1}\n")
                        torch.cuda.empty_cache()
                        gc.collect()
                        error_attempts += 1
                        # The while loop will now restart and try the goals again
                    else:
                        raise e
                            

            # ---------------------------------------------------------
            # 4. UPDATING COUNTERS & LOGGING
            # ---------------------------------------------------------
            global_attempts += 1
            stats[scene_type][subtype]['total'] += 1
            if success:
                global_success += 1
                stats[scene_type][subtype]['success'] += 1

            # Log Formatting logic
            g_idx_log = global_offsets[scene_type] + (scene_num + 1)
            t_s = sum(d['success'] for d in stats[scene_type].values())
            t_t = sum(d['total'] for d in stats[scene_type].values())
            s_s = stats[scene_type][subtype]['success']
            s_t = stats[scene_type][subtype]['total']
            
            progress_str = f"[{global_attempts}/{total_tasks_to_run}] G:{global_success}/{global_attempts} T:{t_s}/{t_t} S:{s_s}/{s_t}"
            res_str = "SUCCESS" if success else "FAILURE"
            
            log_line = f"{g_idx_log:04d}      | {scene_type:<12} | {subtype:<15} | {res_str:<7} | {scene_num:<8} | {progress_str}\n"
            print(log_line.strip())
            with open(log_filename, "a") as f:
                f.write(log_line)

        type_results = [r for (t, _), r in problem_results.items() if t == scene_type]
        if type_results:
            write_metric_summary(log_filename, f"TOP-K / METRICS SO FAR: {scene_type.upper()} "
                                               f"({args.check_method} check)", type_results)

    # 7. FINAL SUMMARY
    with open(log_filename, "a") as f:
        f.write("\n" + "="*40 + "\nFINAL SUMMARY\n" + "="*40 + "\n")
        f.write(f"Total Solved: {global_success}/{global_attempts}\n\n")
        for s_type in SCENE_ORDER:
            if s_type not in stats: continue
            subtypes = stats[s_type]
            t_s = sum(d['success'] for d in subtypes.values())
            t_t = sum(d['total'] for d in subtypes.values())
            f.write(f"TYPE: {s_type.upper()} ({t_s}/{t_t})\n")
            for sub, data in subtypes.items():
                s, t = data['success'], data['total']
                f.write(f"    - {sub:<15}: {s}/{t} ({(s/t)*100 if t>0 else 0:.1f}%)\n")
        f.write("\n" + "=" * 40 + f"\nTOP-K SUCCESS AND COLLISION METRICS ({args.check_method} check)\n"
                + "=" * 40 + "\n")
    all_results = list(problem_results.values())
    if all_results:
        write_metric_summary(log_filename, "ALL PROBLEMS", all_results)
        for s_type in SCENE_ORDER:
            type_results = [r for r in all_results if r["scene_type"] == s_type]
            if not type_results:
                continue
            write_metric_summary(log_filename, f"TYPE: {s_type.upper()}", type_results)
            for sub in OrderedDict.fromkeys(r["subtype"] for r in type_results):
                write_metric_summary(log_filename, f"TYPE: {s_type.upper()} / {sub}",
                                     [r for r in type_results if r["subtype"] == sub])
    with open(log_filename, "a") as f:
        f.write(f"\nBENCHMARK ENDED - {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    print(f"\nBenchmark Complete. Log saved to: {log_filename}")