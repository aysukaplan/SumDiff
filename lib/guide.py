"""
guide.py -- GPU version of IntersectionVolumeGuide (drop-in replacement).

Same class name, constructor, public methods, argument order and output
shapes as the original. The cost and gradient math is unchanged.

What changed (speed only):
  1. Everything runs on self.device. The original created several tensors
     without a device (torch.zeros in get_tf_mat / swept_volume_cost,
     torch.eye in forward_kinematics), so forward kinematics and the swept
     volume were computed on the CPU, with a GPU<->CPU copy for every
     element assignment.
  2. Obstacle boxes are computed once per diffusion step t and cached on the
     GPU. The original rebuilt them with numpy + scipy on every call (twice
     per guide per step for the "sv"/"iv" mix).
  3. Hyperparameters (clearance, expansion, guidance_method, grad_norm) are
     moved to the GPU once at construction. If they are identical for every
     particle (as in the benchmark script), they are stored once and
     broadcast instead of repeated 500 times.
  4. .repeat() is replaced by broadcasting (same values, no copies).
  5. When guidance_method is the same for all particles (0 or 1), only the
     cost that is actually used is computed (the other is multiplied by 0
     in the original).
  6. Link mesh dimensions are parsed once per process, not once per guide.

New helpers for fully-GPU denoising loops (optional):
  guidance_cost(x, start, goal, t)     -> (b,) per-particle cost, differentiable
  get_gradient_torch(x, start, goal, t) -> (b, 7, n) tensor on self.device
"""

import os
import re

import numpy as np
import torch
from einops.layers.torch import Rearrange
from scipy.spatial.transform import Rotation as R

import pybullet_data


# Box vertex sign pattern used by the original get_*_vertices (x, y, z rows, 8 vertices)
_VERTEX_SIGNS = np.array([[-1, 1, 1, -1, -1, 1, 1, -1],
                          [-1, -1, 1, 1, -1, -1, 1, 1],
                          [-1, -1, -1, -1, 1, 1, 1, 1]], dtype=np.float32) * 0.5

_LINK_DIM_CACHE = {}   # mesh folder -> {link_name: dimensions}


def _to_tensor(x, device, dtype=torch.float32):
    """numpy / list / tensor -> tensor on device (no copy if already there)."""
    if torch.is_tensor(x):
        return x.to(device=device, dtype=dtype)
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


class IntersectionVolumeGuide:

    def __init__(self, obstacle_config, device, guide_cfgs, batch_size):
        '''
        Parameters:

        cost_type = 'iv' or 'sv' or 'ipv' (intersection volume or swept volume or interpolated volume)
        grad_norm = True or False (indicates whether to take the norm of the gradient or not)
        '''
        self.device = device
        self.guide_cfgs = guide_cfgs

        self.obstacle_config = np.array(obstacle_config)
        self.obs_ids = []
        self.batch_size = batch_size

        self.static_dh_params = torch.tensor([[0, 0.333, 0, 0],
                                              [0, 0, -torch.pi / 2, 0],
                                              [0, 0.316, torch.pi / 2, 0],
                                              [0.0825, 0, torch.pi / 2, 0],
                                              [-0.0825, 0.384, -torch.pi / 2, 0],
                                              [0, 0, torch.pi / 2, 0],
                                              [0.088, 0, torch.pi / 2, 0],
                                              [0, 0.107, 0, 0],
                                              [0, 0, 0, -torch.pi / 4],
                                              [0.0, 0.1034, 0, 0]], dtype=torch.float32, device=self.device)

        self._vertex_signs = torch.tensor(_VERTEX_SIGNS, device=self.device)
        self.define_link_information()

        self.rearrange_joints = Rearrange('batch channels traj_len -> batch traj_len channels')

        self._prepare_hyperparameters()
        self._prepare_obstacles()

    # ------------------------------------------------------------------
    # One-time setup
    # ------------------------------------------------------------------
    def _prepare_hyperparameters(self):
        """Move per-particle hyperparameters to the GPU once. Arrays that are
        identical for every particle are stored with a leading dim of 1."""
        cfg = self.guide_cfgs

        def per_particle(key, dtype):
            arr = np.asarray(cfg[key])
            uniform = arr.shape[0] > 0 and bool(np.all(arr == arr[:1]))
            return _to_tensor(arr[:1] if uniform else arr, self.device, dtype)

        # float64 like the original numpy obstacle-size arithmetic
        self._clearance = per_particle('clearance', torch.float64)    # (1 or b, T)
        self._expansion = per_particle('expansion', torch.float64)    # (1 or b, T)

        gm = np.asarray(cfg['guidance_method'], dtype=np.float64).reshape(-1)
        gn = np.asarray(cfg['grad_norm'], dtype=np.float64).reshape(-1)
        self._gm_all_zero = bool(np.all(gm == 0))
        self._gm_all_one = bool(np.all(gm == 1))
        self._gm = (float(gm[0]) if np.all(gm == gm[0]) else _to_tensor(gm, self.device))
        self._gn = (float(gn[0]) if np.all(gn == gn[0]) else _to_tensor(gn, self.device).view(-1, 1, 1))

        self._obs_cache = {}

    def _prepare_obstacles(self):
        """Obstacle poses and base sizes on the GPU (once per scene)."""
        oc = np.asarray(self.obstacle_config, dtype=np.float64).reshape(-1, 10)
        no = oc.shape[0]
        tf = np.zeros((no, 4, 4))
        for i in range(no):
            tf[i, :3, :3] = R.from_quat(oc[i, 3:7]).as_matrix()
            tf[i, :3, -1] = oc[i, :3]
        tf[:, -1, -1] = 1.
        self._obs_tf = _to_tensor(tf, self.device)                          # (no, 4, 4)
        self._obs_sizes = _to_tensor(oc[:, 7:], self.device, torch.float64)  # (no, 3)
        self._obs_cache = {}

    def _maybe_update_obstacles(self, obstacle_config):
        if obstacle_config is None or obstacle_config is self.obstacle_config:
            return
        oc = np.asarray(obstacle_config)
        if oc.shape == self.obstacle_config.shape and np.array_equal(oc, self.obstacle_config):
            return
        self.obstacle_config = np.array(oc)
        self._prepare_obstacles()

    # ------------------------------------------------------------------
    # Geometry helpers
    # ------------------------------------------------------------------
    def _box_vertices(self, dims):
        """dims (..., 3) tensor -> homogeneous box vertices (..., 4, 8)."""
        xyz = dims.unsqueeze(-1) * self._vertex_signs                 # (..., 3, 8)
        return torch.cat([xyz, torch.ones_like(xyz[..., :1, :])], dim=-2)

    def _dh_transforms(self, a, d, alpha, q):
        """Modified DH transform, same entries as the original get_tf_mat.
        a, d, alpha broadcast to q's shape; returns (*q.shape, 4, 4)."""
        a, d, alpha = a.expand_as(q), d.expand_as(q), alpha.expand_as(q)
        cq, sq = torch.cos(q), torch.sin(q)
        ca, sa = torch.cos(alpha), torch.sin(alpha)
        zeros, ones = torch.zeros_like(q), torch.ones_like(q)
        row0 = torch.stack([cq, -sq, zeros, a], dim=-1)
        row1 = torch.stack([sq * ca, cq * ca, -sa, -sa * d], dim=-1)
        row2 = torch.stack([sq * sa, cq * sa, ca, ca * d], dim=-1)
        row3 = torch.stack([zeros, zeros, zeros, ones], dim=-1)
        return torch.stack([row0, row1, row2, row3], dim=-2)

    def _joints_btc(self, joint_input):
        """(b, 7, n) tensor/array -> (b, n, 7) tensor on self.device."""
        x = _to_tensor(joint_input, self.device)
        return x.permute(0, 2, 1)

    def _with_endpoints(self, joints, start, goal):
        """joints (b, n, 7) -> (b, n+2, 7) with start / goal prepended / appended.
        start: (7,) ; goal: (7,), (1, 7) or (b, 7)."""
        b, _, c = joints.shape
        start = _to_tensor(start, self.device).reshape(-1, c).expand(b, c)
        goal = _to_tensor(goal, self.device).reshape(-1, c).expand(b, c)
        return torch.cat([start.unsqueeze(1), joints, goal.unsqueeze(1)], dim=1)

    def _link_boxes(self, joints):
        """joints (b, n, 7) -> axis-aligned link boxes link_min, link_max (b, n, 9, 3)."""
        link_transform = self.get_link_transform(joints)               # (b, n, 9, 4, 4)
        link_vertices = (link_transform @ self.link_vertices)[..., :3, :]   # (b, n, 9, 3, 8)
        return torch.min(link_vertices, dim=-1)[0], torch.max(link_vertices, dim=-1)[0]

    @staticmethod
    def _overlap_volumes(link_min, link_max, obs_min, obs_max):
        """link_* (b, n, nl, 3), obs_* (1 or b, no, 3) -> volumes (b, n, nl*no).
        Same ordering as the original (link-major, then obstacle)."""
        b, n = link_min.shape[:2]
        overlap_min = torch.max(link_min.unsqueeze(-2), obs_min[:, None, None])
        overlap_max = torch.min(link_max.unsqueeze(-2), obs_max[:, None, None])
        volumes = torch.prod(torch.clamp(overlap_max - overlap_min, min=0), dim=-1)
        return volumes.reshape(b, n, -1)

    @staticmethod
    def _swept_boxes(link_min, link_max):
        """Boxes covering consecutive configurations: (b, n, nl, 3) -> (b, n-1, nl, 3)."""
        return (torch.min(link_min[:, :-1], link_min[:, 1:]),
                torch.max(link_max[:, :-1], link_max[:, 1:]))

    # ------------------------------------------------------------------
    # Gradient (original API: numpy in, numpy out)
    # ------------------------------------------------------------------
    def get_gradient(self, joint_input, start, goal, t):
        return self.get_gradient_torch(joint_input, start, goal, t).cpu().numpy()

    def get_gradient_torch(self, joint_input, start, goal, t):
        """Same gradient as get_gradient, returned as a (b, 7, n) tensor on self.device."""
        x = _to_tensor(joint_input, self.device).detach().clone().requires_grad_(True)
        cost = self.guidance_cost(x, start, goal, t).sum()
        grad = torch.autograd.grad(cost, x)[0]
        return self._normalize_gradient(grad)

    def guidance_cost(self, joint_input, start, goal, t):
        """Per-particle cost (b,) = (1 - gm) * sum(IV) + gm * sum(SV).
        Differentiable w.r.t. joint_input (b, 7, n)."""
        joints = self._joints_btc(joint_input)
        obs_min, obs_max = self.define_obstacles(self.obstacle_config, t)
        need_iv, need_sv = not self._gm_all_one, not self._gm_all_zero

        if need_sv:   # FK once for the padded trajectory, reused for IV
            link_min, link_max = self._link_boxes(self._with_endpoints(joints, start, goal))
            iv_min, iv_max = link_min[:, 1:-1], link_max[:, 1:-1]
        else:
            iv_min, iv_max = self._link_boxes(joints)

        total = 0.
        if need_iv:
            iv = self._overlap_volumes(iv_min, iv_max, obs_min, obs_max).sum(dim=(1, 2))
            total = total + (1 - self._gm) * iv
        if need_sv:
            sw_min, sw_max = self._swept_boxes(link_min, link_max)
            sv = self._overlap_volumes(sw_min, sw_max, obs_min, obs_max).sum(dim=(1, 2))
            total = total + self._gm * sv
        return total

    def _normalize_gradient(self, grad):
        """(1 - grad_norm) * g + grad_norm * g / (||g|| + 1e-8), per particle."""
        if isinstance(self._gn, float) and self._gn == 0.:
            return grad
        norms = torch.linalg.vector_norm(grad, dim=(1, 2), keepdim=True) + 1e-8
        return (1 - self._gn) * grad + self._gn * (grad / norms)

    # ------------------------------------------------------------------
    # Kinematics
    # ------------------------------------------------------------------
    def get_tf_mat(self, dh_params):
        # dh_params is (batch, traj_len, 4) -> (batch, traj_len, 4, 4)
        return self._dh_transforms(dh_params[:, :, 0], dh_params[:, :, 1],
                                   dh_params[:, :, 2], dh_params[:, :, 3])

    def forward_kinematics(self, joints):
        """
        joints => (batch, traj_len, 7)
        returns   (batch, traj_len, 9, 4, 4); frames 6, 7, 8 are the joint-7 frame
        """
        p = self.static_dh_params
        tf = self._dh_transforms(p[:7, 0], p[:7, 1], p[:7, 2], joints)    # (b, n, 7, 4, 4)
        T = tf[:, :, 0]
        frames = [T]
        for i in range(1, 7):
            T = T @ tf[:, :, i]
            frames.append(T)
        return torch.stack(frames + [T, T], dim=2)

    def get_end_effector_transform(self, joints):
        # joints is (batch, traj_len, 7) -> (batch, traj_len, 4, 4)
        p = self.static_dh_params
        tf = self._dh_transforms(p[:7, 0], p[:7, 1], p[:7, 2], joints)
        tf_static = self._dh_transforms(p[7:, 0], p[7:, 1], p[7:, 2], p[7:, 3])   # (3, 4, 4)
        T = tf[:, :, 0]
        for i in range(1, 7):
            T = T @ tf[:, :, i]
        for i in range(tf_static.shape[0]):
            T = T @ tf_static[i]
        return T

    def get_link_transform(self, joints):
        # (batch, traj_len, 9, 4, 4) @ (9, 4, 4) broadcast
        return self.forward_kinematics(joints) @ self.static_frames

    # ------------------------------------------------------------------
    # Obstacles
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _obstacle_boxes(self, t):
        """Cached (obs_min, obs_max), each (1 or b, no, 3), for diffusion step t."""
        key = int(t)
        if key not in self._obs_cache:
            sizes = self._obs_sizes.unsqueeze(0)                                        # (1, no, 3)
            if key != 0:
                sizes = torch.maximum(sizes, self._expansion[:, key - 1].view(-1, 1, 1))   # expansion
                sizes = sizes + self._clearance[:, key - 1].view(-1, 1, 1)                # clearance
            vertices = self._obs_tf @ self._box_vertices(sizes.float())                 # (B, no, 4, 8)
            self._obs_cache[key] = (torch.min(vertices, dim=-1)[0][:, :, :-1],
                                    torch.max(vertices, dim=-1)[0][:, :, :-1])
        return self._obs_cache[key]

    def define_obstacles(self, obstacle_config, t, batch_size=None):
        """Sets self.obs_min / self.obs_max (batch, no, 3) like the original and
        returns the compact (1 or b, no, 3) versions used internally."""
        self._maybe_update_obstacles(obstacle_config)
        obs_min, obs_max = self._obstacle_boxes(t)
        b = batch_size if batch_size is not None else self.batch_size
        if obs_min.shape[0] == 1 and b is not None:
            self.obs_min, self.obs_max = obs_min.expand(b, -1, -1), obs_max.expand(b, -1, -1)
        else:
            self.obs_min, self.obs_max = obs_min, obs_max
        return obs_min, obs_max

    def get_obstacle_vertices(self, dimensions):
        # dimensions -> (total_batch_size, no, 3) ; returns (total_batch_size, no, 4, 8)
        return self._box_vertices(_to_tensor(dimensions, self.device))

    def get_link_vertices(self, dimensions):
        # dimensions -> (nl, 3) ; returns (nl, 4, 8)
        return self._box_vertices(_to_tensor(dimensions, self.device))

    def define_link_information(self):

        links_folder_path = f'{pybullet_data.getDataPath()}/franka_panda/meshes/collision/'
        if links_folder_path not in _LINK_DIM_CACHE:
            dims = {}
            for file_name in os.listdir(links_folder_path):
                if file_name[-4:] == ".obj":
                    vertices = []
                    with open(links_folder_path + file_name, 'r') as f:
                        for line in f:
                            line = line.strip()
                            if line.startswith('v '):
                                vertices.append([float(c) for c in re.split(r'\s+', line)[1:4]])
                    vertices = np.array(vertices)
                    dims[file_name[:-4]] = np.max(vertices, axis=0) - np.min(vertices, axis=0)
            _LINK_DIM_CACHE[links_folder_path] = dims

        self.link_index_to_name = ['link1', 'link2', 'link3', 'link4', 'link5', 'link6', 'link7',
                                   'hand', 'finger']
        self.link_dimensions_from_name = _LINK_DIM_CACHE[links_folder_path]

        self.link_dimensions = []
        for link_index, link_name in enumerate(self.link_index_to_name):
            link_dimensions = self.link_dimensions_from_name[link_name].copy()
            if link_index == len(self.link_index_to_name) - 1:
                link_dimensions[1] *= 4
            self.link_dimensions.append(link_dimensions)
        self.link_dimensions = torch.tensor(np.array(self.link_dimensions), dtype=torch.float32, device=self.device)

        self.link_vertices = self.get_link_vertices(self.link_dimensions)    # (9, 4, 8)

        self.link_static_joint_frame = [1, 2, 3, 4, 5, 6, 7, 7, 7]
        self.static_frames = torch.tensor([
            [[1., 0., 0., 8.71e-05], [0., 1., 0., -3.709035e-02], [0., 0., 1., -6.851545e-02], [0., 0., 0., 1.]],
            [[1., 0., 0., -8.425e-05], [0., 1., 0., -6.93950016e-02], [0., 0., 1., 3.71961970e-02], [0., 0., 0., 1.]],
            [[1., 0., 0., 0.0414576], [0., 1., 0., 0.0281429], [0., 0., 1., -0.03293086], [0., 0., 0., 1.]],
            [[1., 0., 0., -4.12337575e-02], [0., 1., 0., 3.44296512e-02], [0., 0., 1., 2.79226985e-02], [0., 0., 0., 1.]],
            [[1., 0., 0., 3.3450000e-05], [0., 1., 0., 3.7388050e-02], [0., 0., 1., -1.0619285e-01], [0., 0., 0., 1.]],
            [[1., 0., 0., 4.21935000e-02], [0., 1., 0., 1.52195003e-02], [0., 0., 1., 6.07699933e-03], [0., 0., 0., 1.]],
            [[1., 0., 0., 1.86357500e-02], [0., 1., 0., 1.85788569e-02], [0., 0., 1., 7.94137484e-02], [0., 0., 0., 1.]],
            [[7.07106767e-01, 7.07106795e-01, 0., -1.26717073e-03], [-7.07106795e-01, 7.07106767e-01, 0., -1.25294673e-03],
             [0., 0., 1., 1.27018693e-01], [0., 0., 0., 1.]],
            [[7.07106767e-01, 7.07106795e-01, 0., 9.29352476e-03], [-7.07106795e-01, 7.07106767e-01, 0., 9.28272434e-03],
             [0., 0., 1., 1.92390375e-01], [0., 0., 0., 1.]],
        ], dtype=torch.float32, device=self.device)                         # (9, 4, 4)

    # ------------------------------------------------------------------
    # Costs (original API)
    # ------------------------------------------------------------------
    def cost(self, joint_input, t, batch_size=None):
        # joint_input (b, 7, n) -> volumes (b, n, nl*no)
        obs_min, obs_max = self.define_obstacles(self.obstacle_config, t, batch_size=batch_size)
        link_min, link_max = self._link_boxes(self._joints_btc(joint_input))
        return self._overlap_volumes(link_min, link_max, obs_min, obs_max)

    def interpolation_cost(self, joint_input, start, goal, t):
        # volumes at the 1/4, 1/2, 3/4 points of every segment (incl. start/goal): (b, n+1, nl*no)
        obs_min, obs_max = self.define_obstacles(self.obstacle_config, t)
        traj = self._with_endpoints(self._joints_btc(joint_input), start, goal)
        A, B = traj[:, :-1], traj[:, 1:]
        volumes = 0.
        for w in (0.5, 0.75, 0.25):
            link_min, link_max = self._link_boxes(w * B + (1 - w) * A)
            volumes = volumes + self._overlap_volumes(link_min, link_max, obs_min, obs_max)
        return volumes

    def swept_volume_cost(self, joint_input, start, goal, t, batch_size=None):
        # joint_input (b, 7, n) -> volumes (b, n+1, nl*no)
        obs_min, obs_max = self.define_obstacles(self.obstacle_config, t, batch_size=batch_size)
        traj = self._with_endpoints(self._joints_btc(joint_input), start, goal)
        sw_min, sw_max = self._swept_boxes(*self._link_boxes(traj))
        return self._overlap_volumes(sw_min, sw_max, obs_min, obs_max)

    def swept_volume_cost_final(self, joint_input, t):
        # Original behaviour: the trajectory is padded with ZERO configurations at both ends
        obs_min, obs_max = self.define_obstacles(self.obstacle_config, t)
        joints = self._joints_btc(joint_input)
        zeros = torch.zeros_like(joints[:, :1])
        traj = torch.cat([zeros, joints, zeros], dim=1)
        sw_min, sw_max = self._swept_boxes(*self._link_boxes(traj))
        return self._overlap_volumes(sw_min, sw_max, obs_min, obs_max)

    # ------------------------------------------------------------------
    # Trajectory selection helpers (original API)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def choose_best_trajectory(self, start, goal, trajectories):
        joint_tensor = _to_tensor(np.asarray(trajectories)[:, :, 1:-1], self.device)
        overlap_volumes = torch.sum(self.swept_volume_cost(joint_tensor, start, goal, 0), dim=(1, 2))
        return trajectories[int(torch.argmin(overlap_volumes))]

    @torch.no_grad()
    def choose_best_trajectory_final(self, trajectories):
        joint_tensor = _to_tensor(np.asarray(trajectories)[:, :, 1:-1], self.device)
        overlap_volumes = torch.sum(self.swept_volume_cost_final(joint_tensor, 0), dim=(1, 2))
        return trajectories[int(torch.argmin(overlap_volumes))]

    @torch.no_grad()
    def evaluate_all_trajectories(self, start, goal, trajectories):
        """Costs for ALL trajectories without filtering.
        Returns (trajectories, overlap_volumes tensor (b,))."""
        joint_tensor = _to_tensor(np.asarray(trajectories)[:, :, 1:-1], self.device)
        overlap_volumes = torch.sum(self.swept_volume_cost(joint_tensor, start, goal, 0), dim=(1, 2))
        return trajectories, overlap_volumes

    def smoothness_cost(self, joints, start, goal):
        start = _to_tensor(start, self.device).view(1, 7, 1)   # same broadcasting as the original
        goal = _to_tensor(goal, self.device).view(1, 7, 1)
        return (torch.sum((joints[:, :, 0] - start) ** 2)
                + torch.sum((joints[:, :, 2:-1] - joints[:, :, 1:-2]) ** 2)
                + torch.sum((goal - joints[:, :, -1]) ** 2))

    # ------------------------------------------------------------------
    # Shared-geometry API (original)
    # ------------------------------------------------------------------
    def get_robot_geometry(self, joint_input):
        """FK + link boxes once. Returns link_min, link_max (b, n, 9, 3)."""
        return self._link_boxes(self._joints_btc(joint_input))

    def cost_from_geometry(self, link_min, link_max, t, cost_type="iv"):
        """
        Collision volumes from precomputed link boxes (b, n, nl, 3), against this
        guide's obstacles at step t (t = 0: real obstacle sizes; t >= 1: this
        guide's expansion and clearance for that step).

        cost_type "iv" (default, original): intersection volume at every waypoint,
            returned as (b, n, nl*no).
        cost_type "configured": this guide's own guidance_method from its YAML:
            (1 - gm) * intersection volume + gm * swept volume, where the swept
            volume is the overlap of the box covering two consecutive waypoints
            ("sv" guides: gm = 1, "iv" guides: gm = 0). Returned as volumes whose
            sum is the cost: (b, n, nl*no) for "iv" guides, (b, n-1, nl*no) for
            "sv" guides, both parts concatenated along dim 1 for mixed settings.
        """
        obs_min, obs_max = self.define_obstacles(self.obstacle_config, t)
        if cost_type == "iv":
            return self._overlap_volumes(link_min, link_max, obs_min, obs_max)
        if cost_type != "configured":
            raise ValueError(f"cost_type must be 'iv' or 'configured', got {cost_type!r}")

        gm = self._gm if isinstance(self._gm, float) else self._gm.view(-1, 1, 1)
        parts = []
        if not self._gm_all_one:                                   # intersection-volume part
            iv = self._overlap_volumes(link_min, link_max, obs_min, obs_max)
            parts.append(iv if self._gm_all_zero else (1 - gm) * iv)
        if not self._gm_all_zero:                                  # swept-volume part
            sw_min, sw_max = self._swept_boxes(link_min, link_max)
            sv = self._overlap_volumes(sw_min, sw_max, obs_min, obs_max)
            parts.append(sv if self._gm_all_one else gm * sv)
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)