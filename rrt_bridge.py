"""
rrt_bridge.py -- repair diffusion trajectories with RRT-Connect.

Two modes, same API (repair(traj) -> (repaired or None, info)):

BoundaryBridger ("boundary")
    Keeps the model's interior waypoints and replaces only start -> wp1 and
    wp48 -> goal with collision-free bridges.

WaypointBridger ("all")
    Connects ALL consecutive waypoints:
      - a model edge q[i] -> q[i+1] is kept if its straight line is
        collision-free (with cfg.edge_keep_margin clearance)
      - a colliding edge is replaced by an RRT-Connect bridge
      - a waypoint that is itself in collision is dropped; the bridge goes
        from the previous to the next valid waypoint
      - if a waypoint cannot be reached, up to cfg.max_skip following
        waypoints may be skipped, and up to cfg.max_backtrack accepted links
        may be undone
      - the trajectory always ends EXACTLY at the conditioned goal configuration
        (other IK solutions only if cfg.allow_goal_change=True)

Collision rules (identical to env.benchmark_trajectory / check_collisions)
    - only env.manipulator vs env.obs_ids
    - ANY reported contact point is a collision (incl. small positive distance)
    - nothing is excused at the start pose
    - joint limits: strictly inside the limits, no margin (cfg.eps can add one)
    - edges are straight joint-space lines, as executed by move_joints
    RRT bridges are planned with a clearance margin first (default 1 cm),
    then without it as a fallback.

Usage
    bridger = WaypointBridger(env, start_j, goal_candidates=all_goals)
    repaired, info = bridger.repair(traj)     # traj: (7, T)
    if repaired is not None:                  # repaired: (7, N), N varies
        ok = env.benchmark_trajectory(repaired)
"""

import time
from collections import deque
from dataclasses import dataclass
from functools import lru_cache

import numpy as np


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class BridgeConfig:
    # collision checking
    eps: float = 0.0                  # joint-limit margin (rad); 0 = the benchmark's rule (strictly inside)
    check_resolution: float = 0.01    # max per-joint step (rad) between checked configs on an edge
    plan_margins: tuple = (0.01, 0.0) # clearance (m) tried in order while planning bridges

    # where bridges connect to the model trajectory
    start_connect: tuple = (1, 2, 3)  # start bridge ends at q[k]
    goal_connect: tuple = (1, 2, 3)   # goal bridge starts at q[T-1-k]
    allow_goal_change: bool = False   # False: always end exactly at the conditioned goal
                                      # True : may end at another IK solution of the goal pose
    n_goal_candidates: int = 5        # (allow_goal_change only) nearest IK solutions tried

    # RRT-Connect
    rrt_step: float = 0.15            # max joint-space distance per tree extension (rad)
    rrt_max_iters: int = 3000
    rrt_max_time: float = 1.0         # per RRT-Connect call (s)
    goal_bias: float = 0.1            # P(sample a root of the other tree)
    local_prob: float = 0.6           # P(sample inside a box around the bridge endpoints)
    local_pad: float = 0.5            # padding of that box (rad)

    # post-processing
    shortcut_iters: int = 100
    shortcut_max_time: float = 0.3    # per bridge (s)
    output_max_step: float = 0.1      # max per-joint step (rad) between bridge waypoints; None = off

    # "all" mode (WaypointBridger)
    edge_keep_margin: float = 0.0     # keep a model edge if collision-free with this clearance (m)
    max_skip: int = 2                 # following waypoints a link may skip when the next is unreachable
    max_backtrack: int = 3            # accepted links that may be undone when stuck
    max_invalid_waypoints: int = 12   # reject candidates with more colliding waypoints (None = no limit)
    candidate_max_time: float = 10.0  # total repair time per candidate (s)

    # budgets / checks
    # deterministic=True: every budget is a number of collision checks, so the same
    # seed and inputs always give the same result. deterministic=False: budgets are
    # wall-clock seconds (*_max_time), which depend on machine speed and load.
    deterministic: bool = True
    rrt_max_checks: int = 10000       # per RRT-Connect call
    shortcut_max_checks: int = 3000   # per bridge
    bridge_max_checks: int = 30000    # boundary mode: per bridge, all attempts
    candidate_max_checks: int = 100000  # all mode: per candidate
    bridge_max_time: float = 3.0      # boundary mode: planning time per bridge, all attempts (s)
    final_check: bool = True          # re-check the assembled trajectory with margin 0
    seed: int = 0


# ---------------------------------------------------------------------------
# Collision checking (same rules as check_collisions)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=2048)
def _edge_order(n):
    """Indices 1..n, endpoint first, then midpoints coarse-to-fine, so a
    collision anywhere on an edge is found after few checks."""
    order = [n]
    queue = deque([(0, n)])
    while queue:
        lo, hi = queue.popleft()
        if hi - lo < 2:
            continue
        mid = (lo + hi) // 2
        order.append(mid)
        queue.append((lo, mid))
        queue.append((mid, hi))
    return tuple(order)


class BenchmarkCollisionChecker:
    """Kinematic check: set joints, run collision detection, then count any
    contact point between env.manipulator and any body in env.obs_ids.
    If env.self_collision is enabled, robot self-collision is checked too
    (same link pairs as the benchmark)."""

    def __init__(self, env, margin=0.0, eps=0.0):
        self.client = env.client_id
        self.robot = env.manipulator
        self.joints = list(env.joints)
        self.obs_ids = list(env.obs_ids)
        self.lo = np.asarray(env.joint_lower_limits, dtype=float) + eps
        self.hi = np.asarray(env.joint_upper_limits, dtype=float) - eps
        self.margin = float(margin)
        self.eps = float(eps)
        self.n_checks = 0
        self.env = env
        self.self_check = bool(getattr(env, "self_collision", False))
        # same contact rule as the benchmark (env.contact_counts); original rule if absent
        self.counts = getattr(env, "contact_counts", lambda distance: True)

    def set_joints(self, q):
        for j, v in zip(self.joints, q):
            self.client.resetJointState(self.robot, j, float(v))

    def in_limits(self, q):
        return bool(np.all(q > self.lo) and np.all(q < self.hi))

    def valid(self, q):
        if not self.in_limits(q):
            return False
        self.n_checks += 1
        self.set_joints(q)
        self.client.performCollisionDetection()
        for obs in self.obs_ids:
            if any(self.counts(pt[8]) for pt in self.client.getContactPoints(self.robot, obs)):
                return False
        if self.margin > 0:
            for obs in self.obs_ids:
                if self.client.getClosestPoints(self.robot, obs, self.margin):
                    return False
        if self.self_check and self.env.in_self_collision():
            return False
        return True

    def explain(self, q):
        """Why q fails valid() (same rules), as text; None if q is valid."""
        q = np.asarray(q, dtype=float)
        bad = np.where((q <= self.lo) | (q >= self.hi))[0]
        if len(bad):
            j = int(bad[0])
            lo, hi = self.lo[j] - self.eps, self.hi[j] + self.eps
            rule = ("must be strictly inside (benchmark rule)" if self.eps == 0
                    else f"required at least {self.eps:g} rad inside")
            return f"joint limit: joint {j + 1} = {q[j]:.5f} rad, limits [{lo:.5f}, {hi:.5f}], {rule}"

        def name(link):
            return self.env.link_name(link) if hasattr(self.env, "link_name") else f"link {link}"

        self.set_joints(q)
        self.client.performCollisionDetection()
        for obs in self.obs_ids:
            pts = [pt for pt in self.client.getContactPoints(self.robot, obs) if self.counts(pt[8])]
            if pts:
                c = min(pts, key=lambda pt: pt[8])
                link = c[3] if c[1] == self.robot else c[4]
                return (f"obstacle contact: {name(link)} vs obstacle body {obs}, "
                        f"distance {1000 * c[8]:+.1f} mm ({'gap' if c[8] > 0 else 'overlap'}), "
                        f"{len(pts)} contact point(s)")
        if self.margin > 0:
            for obs in self.obs_ids:
                if self.client.getClosestPoints(self.robot, obs, self.margin):
                    return f"closer than the {1000 * self.margin:.0f} mm planning margin to obstacle body {obs}"
        if self.self_check and self.env.in_self_collision():
            lc = getattr(self.env, "last_contact", None) or {}
            return f"self-collision: {lc.get('robot_link', '?')} vs {lc.get('other', '?')}"
        return None

    def edge_valid(self, qa, qb, resolution, include_end=True):
        """Straight joint-space segment qa -> qb (qa assumed valid)."""
        qa = np.asarray(qa, dtype=float)
        d = np.asarray(qb, dtype=float) - qa
        n = int(np.ceil(np.max(np.abs(d)) / resolution))
        if n == 0:
            return self.valid(qa + d) if include_end else True
        for k in _edge_order(n):
            if k == n and not include_end:
                continue
            if not self.valid(qa + (k / n) * d):
                return False
        return True


# ---------------------------------------------------------------------------
# Budgets
# ---------------------------------------------------------------------------
class Budget:
    """Work limit: wall-clock seconds and/or a number of collision checks.
    A check budget is deterministic (same seed -> same result); a time budget
    is not. A child budget also expires when its parent does."""

    def __init__(self, counter, seconds=None, checks=None, parent=None):
        self.counter, self.parent = counter, parent
        self.t_end = None if seconds is None else time.perf_counter() + seconds
        self.c_end = None if checks is None else counter() + checks

    def expired(self):
        if self.parent is not None and self.parent.expired():
            return True
        if self.t_end is not None and time.perf_counter() > self.t_end:
            return True
        return self.c_end is not None and self.counter() > self.c_end


# ---------------------------------------------------------------------------
# RRT-Connect
# ---------------------------------------------------------------------------
_TRAPPED, _ADVANCED, _REACHED = 0, 1, 2


class _Tree:
    def __init__(self, roots, cap=1024):
        roots = np.atleast_2d(np.asarray(roots, dtype=float))
        cap = max(cap, 2 * len(roots))
        self.q = np.empty((cap, roots.shape[1]))
        self.parent = np.full(cap, -1, dtype=int)
        self.n = 0
        self.n_roots = len(roots)
        for r in roots:
            self.add(r, -1)

    def add(self, q, parent):
        if self.n == len(self.q):
            self.q = np.vstack([self.q, np.empty_like(self.q)])
            self.parent = np.concatenate([self.parent, np.full(len(self.parent), -1, dtype=int)])
        self.q[self.n] = q
        self.parent[self.n] = parent
        self.n += 1
        return self.n - 1

    def nearest(self, q):
        d = self.q[:self.n] - q
        return int(np.argmin(np.einsum('ij,ij->i', d, d)))

    def branch(self, i):
        """Configurations from node i back to its root."""
        out = []
        while i != -1:
            out.append(self.q[i].copy())
            i = self.parent[i]
        return out


def _extend(tree, target, checker, cfg):
    i = tree.nearest(target)
    q_near = tree.q[i].copy()
    d = target - q_near
    dist = float(np.linalg.norm(d))
    if dist < 1e-9:
        return _REACHED, i
    if dist <= cfg.rrt_step:
        q_new, status = target.copy(), _REACHED
    else:
        q_new, status = q_near + d * (cfg.rrt_step / dist), _ADVANCED
    if not checker.edge_valid(q_near, q_new, cfg.check_resolution):
        return _TRAPPED, i
    return status, tree.add(q_new, i)


def _connect(tree, target, checker, cfg, budget):
    while True:
        status, i = _extend(tree, target, checker, cfg)
        if status != _ADVANCED or budget.expired():
            return status, i


def rrt_connect(q_start, goals, checker, cfg, rng, budget):
    """Plan from q_start to ANY of `goals` (k, dof). All inputs must be valid
    for `checker`. Returns a list of configurations or None."""
    q_start = np.asarray(q_start, dtype=float)
    goals = np.atleast_2d(np.asarray(goals, dtype=float))
    ta, tb = _Tree(q_start[None]), _Tree(goals)
    a_is_start = True

    lo, hi = checker.lo, checker.hi
    pts = np.vstack([q_start[None], goals])
    box_lo = np.maximum(pts.min(axis=0) - cfg.local_pad, lo)
    box_hi = np.minimum(pts.max(axis=0) + cfg.local_pad, hi)

    for _ in range(cfg.rrt_max_iters):
        if budget.expired():
            break
        u = rng.random()
        if u < cfg.goal_bias:
            target = tb.q[rng.integers(tb.n_roots)].copy()
        elif u < cfg.goal_bias + cfg.local_prob:
            target = rng.uniform(box_lo, box_hi)
        else:
            target = rng.uniform(lo, hi)

        status, ia = _extend(ta, target, checker, cfg)
        if status != _TRAPPED:
            status_b, ib = _connect(tb, ta.q[ia].copy(), checker, cfg, budget)
            if status_b == _REACHED:
                path = ta.branch(ia)[::-1] + tb.branch(ib)[1:]
                return path if a_is_start else path[::-1]
        ta, tb = tb, ta
        a_is_start = not a_is_start
    return None


# ---------------------------------------------------------------------------
# Path post-processing
# ---------------------------------------------------------------------------
def shortcut(path, checker, cfg, rng, budget):
    """Replace waypoints between random pairs (i, j) with a straight segment
    when that segment is collision-free. Endpoints are never changed."""
    path = [np.asarray(q, dtype=float) for q in path]
    for _ in range(cfg.shortcut_iters):
        if len(path) < 3 or budget.expired():
            break
        i, j = np.sort(rng.choice(len(path), 2, replace=False))
        if j - i < 2:
            continue
        if checker.edge_valid(path[i], path[j], cfg.check_resolution, include_end=False):
            path = path[:i + 1] + path[j:]
    return path


def densify(path, max_step):
    """Insert waypoints on each straight segment so no joint moves more than
    max_step (rad) between consecutive waypoints. Returns (n, dof)."""
    path = [np.asarray(q, dtype=float) for q in path]
    if max_step is None:
        return np.array(path)
    out = [path[0]]
    for qa, qb in zip(path[:-1], path[1:]):
        n = max(1, int(np.ceil(np.max(np.abs(qb - qa)) / max_step)))
        for k in range(1, n):
            out.append(qa + (k / n) * (qb - qa))
        out.append(qb.copy())          # exact endpoint (qa + 1.0 * (qb - qa) can differ in the last bit)
    return np.array(out)


def path_length(path):
    path = np.asarray(path)
    return float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1))) if len(path) > 1 else 0.0


# ---------------------------------------------------------------------------
# Boundary bridger
# ---------------------------------------------------------------------------
class _SegmentCache:
    """Lazy, cached validity of model waypoints and model edges."""

    def __init__(self, q, checker, resolution):
        self.q, self.c, self.res = q, checker, resolution
        self.wp, self.edge = {}, {}

    def _wp(self, i):
        if i not in self.wp:
            self.wp[i] = self.c.valid(self.q[i])
        return self.wp[i]

    def _edge(self, i):  # edge i -> i+1; both waypoints already checked
        if i not in self.edge:
            self.edge[i] = self.c.edge_valid(self.q[i], self.q[i + 1], self.res, include_end=False)
        return self.edge[i]

    def valid(self, a, b):
        """Waypoints a..b and the edges between them (a <= b)."""
        return (all(self._wp(i) for i in range(a, b + 1)) and
                all(self._edge(i) for i in range(a, b)))


# ---------------------------------------------------------------------------
# Shared base
# ---------------------------------------------------------------------------
class _BridgerBase:
    """Create once per scene (after obstacles are spawned), then call
    repair() for each candidate trajectory."""

    mode = None

    def __init__(self, env, start_j, goal_candidates=None, cfg=None):
        self.cfg = cfg if cfg is not None else BridgeConfig()
        self.env = env
        self.rng = np.random.default_rng(self.cfg.seed)
        self.start = np.asarray(start_j, dtype=float).reshape(-1)
        dof = len(self.start)

        self._checkers = {}
        self.check = self._checker(0.0)
        self.planners = [(m, self._checker(m)) for m in self.cfg.plan_margins]

        try:
            self.start_valid = self.check.valid(self.start)
            if (self.cfg.allow_goal_change and goal_candidates is not None
                    and np.size(goal_candidates) > 0):
                g = np.asarray(goal_candidates, dtype=float).reshape(-1, dof)
                keep = np.array([self.check.valid(x) for x in g], dtype=bool)
                self.goals = g[keep]
            else:
                self.goals = np.empty((0, dof))
        finally:
            self.check.set_joints(self.start)

    def _checker(self, margin):
        margin = float(max(margin, 0.0))
        if margin not in self._checkers:
            self._checkers[margin] = BenchmarkCollisionChecker(self.env, margin, self.cfg.eps)
        return self._checkers[margin]

    def _n_checks(self):
        return sum(c.n_checks for c in self._checkers.values())

    def _budget(self, seconds, checks, parent=None):
        """Check-count budget if cfg.deterministic, else wall-clock budget."""
        if self.cfg.deterministic:
            return Budget(self._n_checks, checks=checks, parent=parent)
        return Budget(self._n_checks, seconds=seconds, parent=parent)

    # -- public -------------------------------------------------------------
    def repair(self, traj):
        """traj: (dof, T) with traj[:, 0] = start.
        Returns (repaired (dof, N) or None, info dict)."""
        t0 = time.perf_counter()
        checks0 = self._n_checks()
        info = {"ok": False, "stage": None, "mode": self.mode, "time": 0.0, "n_checks": 0}
        q = np.asarray(traj, dtype=float)
        if q.ndim != 2 or q.shape[0] != len(self.start):
            raise ValueError(f"traj must have shape ({len(self.start)}, T), got {q.shape}")
        q = q.T.copy()          # (T, dof)
        q[0] = self.start       # exact dataset start
        try:
            out = self._repair(q, info)
        finally:
            self.check.set_joints(self.start)
            info["time"] = time.perf_counter() - t0
            info["n_checks"] = self._n_checks() - checks0
        return out, info

    # -- shared helpers -----------------------------------------------------
    def _goal_targets(self, q_from, assigned_goal):
        """Conditioned goal (if valid) plus the nearest valid IK solutions,
        sorted by joint distance to q_from."""
        cands = []
        if self.check.valid(assigned_goal):
            cands.append(np.asarray(assigned_goal, dtype=float))
        if len(self.goals):
            d = np.linalg.norm(self.goals - q_from, axis=1)
            for i in np.argsort(d)[:self.cfg.n_goal_candidates]:
                if not any(np.allclose(self.goals[i], c, atol=1e-6) for c in cands):
                    cands.append(self.goals[i])
        cands.sort(key=lambda g: float(np.linalg.norm(g - q_from)))
        return np.array(cands).reshape(-1, len(self.start))

    def _rrt_link(self, q_from, targets, budget):
        """RRT-Connect from q_from to any of targets, trying each margin in
        cfg.plan_margins. Returns (path, 'rrt', margin) or None."""
        cfg = self.cfg
        for margin, checker in self.planners:
            if budget.expired():
                return None
            if not checker.valid(q_from):
                continue        # endpoint too close for this margin -> next margin
            tg = np.array([g for g in targets if checker.valid(g)]).reshape(-1, len(q_from))
            if len(tg) == 0:
                continue
            rrt_budget = self._budget(cfg.rrt_max_time, cfg.rrt_max_checks, parent=budget)
            path = rrt_connect(q_from, tg, checker, cfg, self.rng, rrt_budget)
            if path is not None:
                path = shortcut(path, checker, cfg, self.rng,
                                self._budget(cfg.shortcut_max_time, cfg.shortcut_max_checks))
                return path, "rrt", margin
        return None

    def _final_check(self, out):
        res = self.cfg.check_resolution
        return all(self.check.edge_valid(out[i], out[i + 1], res) for i in range(len(out) - 1))


# ---------------------------------------------------------------------------
# Mode "boundary": bridge only start -> wp1 and wp48 -> goal
# ---------------------------------------------------------------------------
class BoundaryBridger(_BridgerBase):
    mode = "boundary"

    def _repair(self, q, info):
        cfg = self.cfg
        T = len(q)
        if not self.start_valid:
            info["stage"] = "start_in_collision"   # the benchmark fails for every candidate
            info["detail"] = "start: " + str(self.check.explain(self.start))
            return None

        s_idx = sorted(k for k in cfg.start_connect if 1 <= k <= T - 2)
        g_idx = sorted((T - 1 - k for k in cfg.goal_connect if 1 <= T - 1 - k <= T - 2), reverse=True)
        if not s_idx or not g_idx or max(s_idx) > min(g_idx):
            raise ValueError("trajectory too short for cfg.start_connect / cfg.goal_connect")
        a, b = max(s_idx), min(g_idx)

        seg = _SegmentCache(q, self.check, cfg.check_resolution)

        # 1. model interior kept by every repair option
        if not seg.valid(a, b):
            info["stage"] = "interior"
            return None

        # 2. start bridge: start -> q[js]
        budget = self._budget(cfg.bridge_max_time, cfg.bridge_max_checks)
        start_res, js = None, None
        for js in s_idx:
            if seg.valid(js, a):
                start_res = self._plan(self.start, q[js][None], budget)
                if start_res is not None:
                    break
        if start_res is None:
            info["stage"] = "start_bridge"
            return None

        # 3. goal bridge: q[jg] -> nearest valid goal configuration
        budget = self._budget(cfg.bridge_max_time, cfg.bridge_max_checks)
        goal_res, jg, had_targets = None, None, False
        for jg in g_idx:
            if not seg.valid(b, jg):
                continue
            targets = self._goal_targets(q[jg], q[-1])
            if len(targets) == 0:
                continue
            had_targets = True
            goal_res = self._plan(q[jg], targets, budget)
            if goal_res is not None:
                break
        if goal_res is None:
            info["stage"] = "goal_bridge" if had_targets else "no_goal"
            if not had_targets:
                info["detail"] = "conditioned goal: " + str(self.check.explain(q[-1]))
            return None

        # 4. assemble: start bridge + untouched interior + goal bridge
        start_path = densify(start_res[0], cfg.output_max_step)   # start .. q[js]
        goal_path = densify(goal_res[0], cfg.output_max_step)     # q[jg] .. goal
        out = np.vstack([start_path, q[js + 1:jg], goal_path])
        if not cfg.allow_goal_change and not np.array_equal(out[-1], q[-1]):
            info["stage"] = "goal_mismatch"        # safety net; should never happen
            return None

        if cfg.final_check and not self._final_check(out):
            info["stage"] = "final_check"
            return None

        info.update(
            ok=True, stage="done",
            start_connect=int(js), goal_connect=int(jg),
            start_method=start_res[1], goal_method=goal_res[1],
            start_margin=start_res[2], goal_margin=goal_res[2],
            start_bridge_rad=path_length(start_path), goal_bridge_rad=path_length(goal_path),
            goal_changed=not np.allclose(goal_path[-1], q[-1], atol=1e-6),
            n_waypoints=len(out),
        )
        return out.T

    def _plan(self, q_from, targets, budget):
        """Straight line first, then RRT-Connect, for each margin in order.
        Returns (path, method, margin) or None."""
        cfg = self.cfg
        for margin, checker in self.planners:
            if budget.expired():
                return None
            if not checker.valid(q_from):
                continue
            tg = np.array([g for g in targets if checker.valid(g)]).reshape(-1, len(q_from))
            if len(tg) == 0:
                continue
            for g in tg:        # what move_joints would execute without repair
                if checker.edge_valid(q_from, g, cfg.check_resolution, include_end=False):
                    return [q_from.copy(), g.copy()], "direct", margin
            rrt_budget = self._budget(cfg.rrt_max_time, cfg.rrt_max_checks, parent=budget)
            path = rrt_connect(q_from, tg, checker, cfg, self.rng, rrt_budget)
            if path is not None:
                path = shortcut(path, checker, cfg, self.rng,
                                self._budget(cfg.shortcut_max_time, cfg.shortcut_max_checks))
                return path, "rrt", margin
        return None


# ---------------------------------------------------------------------------
# Mode "all": connect every consecutive pair of waypoints
# ---------------------------------------------------------------------------
class WaypointBridger(_BridgerBase):
    mode = "all"

    def __init__(self, env, start_j, goal_candidates=None, cfg=None):
        super().__init__(env, start_j, goal_candidates, cfg)
        self.keep_check = self._checker(self.cfg.edge_keep_margin)

    def _link(self, q_from, targets, budget):
        """Straight line (kept if collision-free with edge_keep_margin), else
        RRT-Connect. Returns (path, method, margin) or None."""
        cfg = self.cfg
        for g in targets:
            if (self.keep_check.valid(g) and
                    self.keep_check.edge_valid(q_from, g, cfg.check_resolution, include_end=False)):
                return [q_from.copy(), g.copy()], "straight", cfg.edge_keep_margin
        return self._rrt_link(q_from, targets, budget)

    def _repair(self, q, info):
        cfg = self.cfg
        T = len(q)
        info.update(n_invalid_wp=None, n_backtracks=0, failed_at_wp=None)
        if not self.start_valid:
            info["stage"] = "start_in_collision"   # the benchmark fails for every candidate
            info["detail"] = "start: " + str(self.check.explain(self.start))
            return None

        # 1. anchors = start, every collision-free interior waypoint, goal
        interior_ok = [self.check.valid(q[i]) for i in range(1, T - 1)]
        n_invalid = int(len(interior_ok) - np.sum(interior_ok))
        info["n_invalid_wp"] = n_invalid
        if cfg.max_invalid_waypoints is not None and n_invalid > cfg.max_invalid_waypoints:
            info["stage"] = "too_many_invalid"     # cheap reject
            return None
        if not self.check.valid(q[-1]) and len(self.goals) == 0:
            info["stage"] = "no_goal"
            info["detail"] = "conditioned goal: " + str(self.check.explain(q[-1]))
            return None
        anchors = [0] + [i for i, ok in zip(range(1, T - 1), interior_ok) if ok] + [T - 1]
        n = len(anchors)

        # 2. link anchors in order: next anchor first, then skip ahead,
        #    then backtrack (undo the previous link) when stuck
        budget = self._budget(cfg.candidate_max_time, cfg.candidate_max_checks)
        chain, links, skip_from, backtracks = [0], [], {}, 0
        while chain[-1] != n - 1:
            if budget.expired():
                info["stage"] = "timeout"
                info["failed_at_wp"] = int(anchors[chain[-1]])
                return None
            i = chain[-1]
            q_from = q[anchors[i]]
            j0 = skip_from.get(i, i + 1)
            linked = False
            for j in range(j0, min(j0 + 1 + cfg.max_skip, n)):
                targets = (self._goal_targets(q_from, q[-1]) if j == n - 1
                           else q[anchors[j]][None])
                if len(targets) == 0:
                    continue
                res = self._link(q_from, targets, budget)
                if res is not None:
                    chain.append(j)
                    links.append(res)
                    linked = True
                    break
            if not linked:
                if backtracks >= cfg.max_backtrack or len(chain) == 1:
                    info["stage"] = "connect"
                    info["failed_at_wp"] = int(anchors[i])
                    return None
                backtracks += 1
                bad = chain.pop()
                links.pop()
                skip_from[chain[-1]] = bad + 1     # from the previous anchor, jump past `bad`
        info["n_backtracks"] = backtracks

        # 3. assemble; model edges are kept exactly, everything else densified
        out = [self.start]
        n_model = n_rrt = n_new_straight = 0
        model_rad = new_rad = 0.0
        for (path, method, _), a, b in zip(links, chain[:-1], chain[1:]):
            ia, ib = anchors[a], anchors[b]
            is_model_edge = (method == "straight" and ib == ia + 1 and
                             np.allclose(path[-1], q[ib], atol=1e-9))
            if is_model_edge:
                seg = np.asarray(path)
                n_model += 1
                model_rad += path_length(seg)
            else:
                seg = densify(path, cfg.output_max_step)
                new_rad += path_length(seg)
                if method == "rrt":
                    n_rrt += 1
                else:
                    n_new_straight += 1        # straight line that skips waypoints / changes goal
            out.extend(seg[1:])
        out = np.asarray(out)
        if not cfg.allow_goal_change and not np.array_equal(out[-1], q[-1]):
            info["stage"] = "goal_mismatch"        # safety net; should never happen
            return None

        if cfg.final_check and not self._final_check(out):
            info["stage"] = "final_check"
            return None

        kept_wp = len(chain) - 2                   # interior waypoints still in the path
        info.update(
            ok=True, stage="done",
            n_links=len(links), n_model_links=n_model, n_rrt_links=n_rrt,
            n_new_straight_links=n_new_straight,
            n_dropped_wp=int((T - 2) - kept_wp),
            model_rad=model_rad, new_rad=new_rad,
            goal_changed=not np.allclose(out[-1], q[-1], atol=1e-6),
            n_waypoints=len(out),
        )
        return out.T


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
def format_bridge_info(info):
    """One-line log summary of a repair() result (either mode)."""
    tag = f"BRIDGE({info.get('mode')})"
    if not info.get("ok"):
        where = f" at wp {info['failed_at_wp']}" if info.get("failed_at_wp") is not None else ""
        detail = f" | {info['detail']}" if info.get("detail") else ""
        return (f"{tag} FAILED at '{info.get('stage')}'{where} "
                f"({info['time']:.2f}s, {info['n_checks']} checks){detail}")

    if info.get("mode") == "boundary":
        return (f"{tag} | start->wp{info['start_connect']}: {info['start_method']} "
                f"({info['start_bridge_rad']:.2f} rad, margin {info['start_margin']}) | "
                f"wp{info['goal_connect']}->goal: {info['goal_method']} "
                f"({info['goal_bridge_rad']:.2f} rad, margin {info['goal_margin']}"
                f"{', goal changed' if info['goal_changed'] else ''}) | "
                f"{info['n_waypoints']} wp | {info['time']:.2f}s, {info['n_checks']} checks")

    total = info["model_rad"] + info["new_rad"]
    share = 100.0 * info["new_rad"] / total if total > 0 else 0.0
    return (f"{tag} | {info['n_links']} links: {info['n_model_links']} model, "
            f"{info['n_rrt_links']} rrt, {info['n_new_straight_links']} straight-skip | "
            f"dropped {info['n_dropped_wp']} wp ({info['n_invalid_wp']} in collision), "
            f"{info['n_backtracks']} backtracks | "
            f"path {total:.2f} rad, {info['new_rad']:.2f} not from model ({share:.0f}%)"
            f"{' | goal changed' if info['goal_changed'] else ''} | "
            f"{info['n_waypoints']} wp | {info['time']:.2f}s, {info['n_checks']} checks")