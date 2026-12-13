"""

  - X_t, noise, posterior step, X0 estimate and guidance update are torch
    tensors on diffuser.device; one copy back to numpy at the end
  - the guide cost (_calculate_total_costs_x0_hybrid) evaluates every guide at
    t = 0, so guides with the same obstacles give identical costs. The overlap
    is computed once, and the gradient is accumulated exactly the way autograd
    accumulates it over n identical guides 

Noise:
  noise_source="numpy"  DEFAULT. Draws the exact same numpy random numbers as
                        the original loop (incl. its t == 1 behaviour), so a
                        given seed gives the same trajectories as the original
                        loop, bit for bit.
  noise_source="torch"  GPU random numbers: a DIFFERENT random stream, so every
                        trajectory differs from the original loop for the same
                        seed (same distribution). Not faster in practice.

"""

import time

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Guide cost 
# ---------------------------------------------------------------------------
def group_guides(guides, t_cost=0):
    """Group guides whose obstacle boxes at step t_cost are identical.
    Returns a list of {"min", "max", "count"} or None if the guides do not
    expose the GPU-guide internals (then the original cost path is used)."""
    guide_list = guides if isinstance(guides, (list, tuple)) else [guides]
    if not all(hasattr(g, "_overlap_volumes") for g in guide_list):
        return None
    groups = []
    for g in guide_list:
        o_min, o_max = g.define_obstacles(g.obstacle_config, t_cost)
        for grp in groups:
            if (grp["min"].shape == o_min.shape and torch.equal(grp["min"], o_min)
                    and torch.equal(grp["max"], o_max)):
                grp["count"] += 1
                break
        else:
            groups.append({"min": o_min, "max": o_max, "count": 1})
    return groups


class _AccumulateGradK(torch.autograd.Function):
    """Identity in forward. In backward returns g + g + ... (k terms, added one
    after another) -- exactly what autograd accumulates when one tensor feeds
    k identical branches, as in the original per-guide loop."""

    @staticmethod
    def forward(ctx, x, k):
        ctx.k = k
        return x.clone()

    @staticmethod
    def backward(ctx, grad):
        acc = grad
        for _ in range(ctx.k - 1):
            acc = acc + grad
        return acc, None


def hybrid_total_cost(guides, groups, X0_hat, batch_size, t_cost=0, cost_type="iv"):
    """
    Returns (grad_target, total):
      total        (batch,) per-particle cost, summed over guides in guide order
      grad_target  (batch,) differentiate grad_target.sum() w.r.t. X0_hat to get
                   the original gradient (bit-identical)
    t_cost    -- step whose obstacle expansion / clearance each guide uses (0 = original)
    cost_type -- "iv" (original) or "configured" (each guide's own iv / sv setting),
                 see guide.cost_from_geometry"""
    guide_list = guides if isinstance(guides, (list, tuple)) else [guides]
    l_min, l_max = guide_list[0].get_robot_geometry(X0_hat)
    link_min, link_max = l_min.clone(), l_max.clone()
    total = torch.zeros(batch_size, device=X0_hat.device, dtype=X0_hat.dtype)

    if t_cost != 0 or cost_type != "iv":
        # each guide's own cost (different obstacles and/or iv / sv per guide)
        for g in guide_list:
            raw = g.cost_from_geometry(link_min, link_max, t_cost, cost_type)
            total = total + raw.reshape(batch_size, -1).sum(dim=1)
        return total, total

    if groups is None or len(groups) != 1:
        # guides with different obstacles (or old guide): original per-guide loop
        for g in guide_list:
            raw = g.cost_from_geometry(link_min, link_max, 0)
            total = total + (raw.reshape(batch_size, -1).sum(dim=1) if raw.ndim > 1 else raw)
        return total, total

    # all guides identical: one overlap, original gradient accumulation
    grp, k = groups[0], groups[0]["count"]
    if k > 1:
        link_min = _AccumulateGradK.apply(link_min, k)
        link_max = _AccumulateGradK.apply(link_max, k)
    cost = guide_list[0]._overlap_volumes(link_min, link_max, grp["min"], grp["max"])
    cost = cost.reshape(batch_size, -1).sum(dim=1)
    cost_value = cost.detach()
    for _ in range(k):                      # same summation order as the original
        total = total + cost_value
    return cost, total


def _with_true_endpoints(X, start_t, goal_t):
    """X (b, c, n) with its first / last waypoint replaced by the real start / goal.
    Gradients still flow to waypoints 1 .. n-2 (the endpoints get none)."""
    b = X.shape[0]
    s = start_t.to(X.dtype).reshape(1, -1, 1).expand(b, -1, 1)
    g = goal_t.to(X.dtype).reshape(b, -1, 1)
    return torch.cat([s, X[:, :, 1:-1], g], dim=2)


def _cost_settings(cost_step, cost_type):
    if cost_step not in ("zero", "current"):
        raise ValueError(f"cost_step must be 'zero' or 'current', got {cost_step!r}")
    if cost_type not in ("iv", "configured"):
        raise ValueError(f"cost_type must be 'iv' or 'configured', got {cost_type!r}")
    return cost_step == "zero" and cost_type == "iv"          # True = original cost


# ---------------------------------------------------------------------------
# Posterior step (same formula as Diffusion.p_sample_using_posterior)
# ---------------------------------------------------------------------------
def p_sample_using_posterior_torch(diffuser, xt, t, eps, z):
    """xt_prev = (xt - (1 - a) / sqrt(1 - a_bar) * eps) / sqrt(a) + beta * z, in float64."""
    alpha = float(diffuser.alpha[t - 1])
    alpha_bar = float(diffuser.alpha_bar[t - 1])
    beta = float(diffuser.beta[t - 1])
    c1 = (1 - alpha) / np.sqrt(1 - alpha_bar)
    # The divisor is a GPU tensor on purpose: PyTorch computes "CUDA tensor /
    # Python scalar" as x * (1 / scalar), which rounds differently from numpy's
    # true division and made the loops drift apart.
    sqrt_alpha = torch.tensor(np.sqrt(alpha), dtype=torch.float64, device=xt.device)
    return (xt.double() - c1 * eps.double()) / sqrt_alpha + beta * z


# ---------------------------------------------------------------------------
# Denoising loop
# ---------------------------------------------------------------------------
def denoise_gradient_only_siu_gpu(diffuser, model, guides, traj_len, num_channels, guidance_schedule,
                                  batch_size=500, start=None, goal=None, condition=True,
                                  benchmarking=False, start_step=64,
                                  noise_source="numpy", verbose_timing=False,
                                  cost_step="zero", cost_type="iv"):
    """
    Denoising using ONLY gradient guidance, fully on the GPU.
    Returns (X_0 numpy (batch, channels, traj_len) float64, running_costs numpy (batch,) float32),
    like the original method.
    """
    device = diffuser.device
    T = diffuser.T
    original_cost = _cost_settings(cost_step, cost_type)

    # --- inputs on the GPU (once) ---
    goal = np.asarray(goal, dtype=np.float32)
    if goal.ndim == 1:
        goal = np.broadcast_to(goal, (batch_size, num_channels))
    assert goal.shape == (batch_size, num_channels), f"goal shape {goal.shape}"
    start_t = torch.as_tensor(np.asarray(start), device=device)                    # (c,)
    goal_t = torch.as_tensor(np.ascontiguousarray(goal), device=device)            # (b, c) float32
    schedule_t = torch.as_tensor(np.asarray(guidance_schedule, dtype=np.float64),
                                 device=device)                                    # (b, T)
    time_inputs = torch.arange(T + 1, device=device, dtype=torch.float32)
    groups = group_guides(guides, t_cost=0)

    # --- 1. initialization (float32, like the original) ---
    if noise_source == "numpy":
        X_t = torch.as_tensor(np.random.normal(size=(batch_size, num_channels, traj_len)).astype(np.float32),
                              device=device)
    else:
        X_t = torch.randn((batch_size, num_channels, traj_len), device=device, dtype=torch.float32)
    X_t[:, :, 0] = start_t
    X_t[:, :, -1] = goal_t

    running_costs = torch.zeros(batch_size, device=device, dtype=torch.float32)
    timing = {"model": 0.0, "guidance": 0.0, "posterior": 0.0}

    def _tick():
        if verbose_timing and "cuda" in str(device):
            torch.cuda.synchronize()
        return time.perf_counter()

    model.eval()
    for t in range(T, 0, -1):
        # --- STEP 1: MODEL PREDICTION ---
        t0 = _tick()
        X_input = X_t.float()
        with torch.no_grad():
            epsilon = model(X_input, time_inputs[t:t + 1])
        t1 = _tick()

        # noise for the posterior step
        if noise_source == "numpy":
            z_np = np.random.multivariate_normal(mean=np.zeros(traj_len), cov=np.eye(traj_len),
                                                 size=(batch_size, num_channels))
            z_np[np.where(t == 1), :, :] = 0           # same statement as the original
            z = torch.as_tensor(z_np, device=device)
        elif t == 1:
            z = torch.zeros((batch_size, num_channels, traj_len), device=device, dtype=torch.float64)
        else:
            z = torch.randn((batch_size, num_channels, traj_len), device=device, dtype=torch.float64)

        X_prev = p_sample_using_posterior_torch(diffuser, X_t, t, epsilon, z)    # float64
        t2 = _tick()

        # --- STEP 2: GRADIENT GUIDANCE ---
        if t <= start_step:
            alpha_bar_t = float(diffuser.alpha_bar[t - 1])
            beta_bar_t = 1 - alpha_bar_t
            with torch.no_grad():
                X0_hat = (X_input - np.sqrt(beta_bar_t) * epsilon) / np.sqrt(alpha_bar_t)

            X0_leaf = X0_hat.detach().clone().requires_grad_(True)
            if original_cost:
                grad_target, total_costs = hybrid_total_cost(guides, groups, X0_leaf, batch_size)
            else:
                X0_eval = (_with_true_endpoints(X0_leaf, start_t, goal_t) if cost_type == "configured"
                           else X0_leaf)
                grad_target, total_costs = hybrid_total_cost(
                    guides, groups, X0_eval, batch_size,
                    t_cost=(t if cost_step == "current" else 0), cost_type=cost_type)
            grad = torch.autograd.grad(outputs=grad_target.sum(), inputs=X0_leaf,
                                       retain_graph=False, allow_unused=True)[0]
            if grad is not None:
                scale = schedule_t[:, t - 1].view(-1, 1, 1)                        # (b, 1, 1) float64
                X_prev[:, :, 1:-1] -= scale * grad[:, :, 1:-1].double()
            running_costs = total_costs.detach()
        t3 = _tick()

        # --- STEP 3: WRAP UP ---
        X_t = X_prev
        if condition:
            X_t[:, :, 0] = start_t
            X_t[:, :, -1] = goal_t

        if verbose_timing:
            timing["model"] += t1 - t0
            timing["posterior"] += t2 - t1
            timing["guidance"] += t3 - t2

    if verbose_timing:
        total = sum(timing.values())
        print("denoise timing: " + " | ".join(
            f"{k} {v:.2f}s ({100 * v / max(total, 1e-9):.0f}%)" for k, v in timing.items()))

    return X_t.cpu().numpy(), running_costs.cpu().numpy()


# ---------------------------------------------------------------------------
# Ablation: guidance on the noisy trajectory produced by the denoising step
# ---------------------------------------------------------------------------
def denoise_gradient_noisy_gpu(diffuser, model, guides, traj_len, num_channels, guidance_schedule,
                               batch_size=500, start=None, goal=None, condition=True,
                               benchmarking=False, start_step=64,
                               noise_source="numpy", verbose_timing=False,
                               cost_step="zero", cost_type="iv"):
    """
    Same as denoise_gradient_only_siu_gpu, except for ONE thing: the guidance cost
    and its gradient are computed on the noisy trajectory PRODUCED by the denoising
    step, x_{t-1} (the posterior sample, before the nudge), instead of on the
    predicted final trajectory x0_hat.

        method   (denoise_gradient_only_siu_gpu): grad = d C(x0_hat) / d x0_hat
        ablation (this function)                : grad = d C(x_{t-1}) / d x_{t-1}
        both                                    : x_{t-1}[1:-1] -= scale * grad[1:-1]

    Everything else is identical: model, noise (same random numbers for the same
    seed), posterior step, guidance schedule, start_step, endpoint fixing, cost
    function, and the returned cost used to select the candidate (the cost of the
    last guided step; at t = 1 that is the cost of the produced x_0 itself).
    Returns (X_0 numpy (batch, channels, traj_len) float64, running_costs numpy (batch,) float32).
    """
    device = diffuser.device
    T = diffuser.T
    original_cost = _cost_settings(cost_step, cost_type)

    # --- inputs on the GPU (once) ---
    goal = np.asarray(goal, dtype=np.float32)
    if goal.ndim == 1:
        goal = np.broadcast_to(goal, (batch_size, num_channels))
    assert goal.shape == (batch_size, num_channels), f"goal shape {goal.shape}"
    start_t = torch.as_tensor(np.asarray(start), device=device)                    # (c,)
    goal_t = torch.as_tensor(np.ascontiguousarray(goal), device=device)            # (b, c) float32
    schedule_t = torch.as_tensor(np.asarray(guidance_schedule, dtype=np.float64),
                                 device=device)                                    # (b, T)
    time_inputs = torch.arange(T + 1, device=device, dtype=torch.float32)
    groups = group_guides(guides, t_cost=0)

    # --- 1. initialization (float32, like the original) ---
    if noise_source == "numpy":
        X_t = torch.as_tensor(np.random.normal(size=(batch_size, num_channels, traj_len)).astype(np.float32),
                              device=device)
    else:
        X_t = torch.randn((batch_size, num_channels, traj_len), device=device, dtype=torch.float32)
    X_t[:, :, 0] = start_t
    X_t[:, :, -1] = goal_t

    running_costs = torch.zeros(batch_size, device=device, dtype=torch.float32)
    timing = {"model": 0.0, "guidance": 0.0, "posterior": 0.0}

    def _tick():
        if verbose_timing and "cuda" in str(device):
            torch.cuda.synchronize()
        return time.perf_counter()

    model.eval()
    for t in range(T, 0, -1):
        # --- STEP 1: MODEL PREDICTION ---
        t0 = _tick()
        X_input = X_t.float()
        with torch.no_grad():
            epsilon = model(X_input, time_inputs[t:t + 1])
        t1 = _tick()

        # noise for the posterior step
        if noise_source == "numpy":
            z_np = np.random.multivariate_normal(mean=np.zeros(traj_len), cov=np.eye(traj_len),
                                                 size=(batch_size, num_channels))
            z_np[np.where(t == 1), :, :] = 0           # same statement as the original
            z = torch.as_tensor(z_np, device=device)
        elif t == 1:
            z = torch.zeros((batch_size, num_channels, traj_len), device=device, dtype=torch.float64)
        else:
            z = torch.randn((batch_size, num_channels, traj_len), device=device, dtype=torch.float64)

        X_prev = p_sample_using_posterior_torch(diffuser, X_t, t, epsilon, z)    # x_{t-1}, float64
        t2 = _tick()

        # --- STEP 2: GRADIENT GUIDANCE on the produced noisy trajectory x_{t-1} ---
        if t <= start_step:
            X_leaf = X_prev.float().detach().clone().requires_grad_(True)
            if original_cost:
                grad_target, total_costs = hybrid_total_cost(guides, groups, X_leaf, batch_size)
            else:
                X_eval = (_with_true_endpoints(X_leaf, start_t, goal_t) if cost_type == "configured"
                          else X_leaf)
                grad_target, total_costs = hybrid_total_cost(
                    guides, groups, X_eval, batch_size,
                    t_cost=(t if cost_step == "current" else 0), cost_type=cost_type)
            grad = torch.autograd.grad(outputs=grad_target.sum(), inputs=X_leaf,
                                       retain_graph=False, allow_unused=True)[0]
            if grad is not None:
                scale = schedule_t[:, t - 1].view(-1, 1, 1)                        # (b, 1, 1) float64
                X_prev[:, :, 1:-1] -= scale * grad[:, :, 1:-1].double()
            running_costs = total_costs.detach()
        t3 = _tick()

        # --- STEP 3: WRAP UP ---
        X_t = X_prev
        if condition:
            X_t[:, :, 0] = start_t
            X_t[:, :, -1] = goal_t

        if verbose_timing:
            timing["model"] += t1 - t0
            timing["posterior"] += t2 - t1
            timing["guidance"] += t3 - t2

    if verbose_timing:
        total = sum(timing.values())
        print("denoise timing: " + " | ".join(
            f"{k} {v:.2f}s ({100 * v / max(total, 1e-9):.0f}%)" for k, v in timing.items()))

    return X_t.cpu().numpy(), running_costs.cpu().numpy()


# ---------------------------------------------------------------------------
# Ablation: parallel denoising per cost (instead of the sum of costs)
# ---------------------------------------------------------------------------
def guide_of_particles(batch_size, n_guides):
    """Guide index of every particle in the parallel-costs ablation: contiguous blocks
    from np.array_split, e.g. 500 particles / 12 guides -> 8 blocks of 42, 4 blocks of 41."""
    out = np.empty(batch_size, dtype=int)
    for g, rows in enumerate(np.array_split(np.arange(batch_size), n_guides)):
        out[rows] = g
    return out


def denoise_gradient_parallel_costs_gpu(diffuser, model, guides, traj_len, num_channels, guidance_schedule,
                                        batch_size=500, start=None, goal=None, condition=True,
                                        benchmarking=False, start_step=64,
                                        noise_source="numpy", verbose_timing=False,
                                        cost_step="zero", cost_type="iv"):
    """
    Same as denoise_gradient_only_siu_gpu, except for ONE thing: instead of guiding
    every particle with the SUM of all guides' costs, the particles are split into
    len(guides) groups (contiguous blocks, see guide_of_particles) and each group is
    guided by the cost of ONE guide only.

        method   : grad_i = d/dx0_hat_i  sum_g C_g(x0_hat_i)        for every particle i
        ablation : grad_i = d/dx0_hat_i  C_{g(i)}(x0_hat_i)         g(i) = the particle's guide

    Each guide's cost is the same per-guide term as in the method
    (Diffusion._calculate_total_costs_x0_hybrid): cost_from_geometry(..., t = 0).
    Everything else is identical: model, noise (same random numbers for the same seed),
    posterior step, x0_hat, guidance schedule, start_step, endpoint fixing.

    Candidate selection is also unchanged: the returned cost is the method's cost
    (sum over all guides on x0_hat) from the last guided step, for every particle.
    Returns (X_0 numpy (batch, channels, traj_len) float64, running_costs numpy (batch,) float32).
    """
    device = diffuser.device
    T = diffuser.T
    original_cost = _cost_settings(cost_step, cost_type)
    guide_list = guides if isinstance(guides, (list, tuple)) else [guides]

    # --- inputs on the GPU (once) ---
    goal = np.asarray(goal, dtype=np.float32)
    if goal.ndim == 1:
        goal = np.broadcast_to(goal, (batch_size, num_channels))
    assert goal.shape == (batch_size, num_channels), f"goal shape {goal.shape}"
    start_t = torch.as_tensor(np.asarray(start), device=device)                    # (c,)
    goal_t = torch.as_tensor(np.ascontiguousarray(goal), device=device)            # (b, c) float32
    schedule_t = torch.as_tensor(np.asarray(guidance_schedule, dtype=np.float64),
                                 device=device)                                    # (b, T)
    time_inputs = torch.arange(T + 1, device=device, dtype=torch.float32)
    groups = group_guides(guides, t_cost=0)          # only for the selection cost (method's sum)

    # particle groups: rows of each guide, and that guide's obstacle boxes at t = 0
    assignment = guide_of_particles(batch_size, len(guide_list))
    group_rows = [torch.as_tensor(np.where(assignment == g)[0], device=device)
                  for g in range(len(guide_list))]
    group_boxes = [g.define_obstacles(g.obstacle_config, 0) for g in guide_list]

    # --- 1. initialization (float32, like the original) ---
    if noise_source == "numpy":
        X_t = torch.as_tensor(np.random.normal(size=(batch_size, num_channels, traj_len)).astype(np.float32),
                              device=device)
    else:
        X_t = torch.randn((batch_size, num_channels, traj_len), device=device, dtype=torch.float32)
    X_t[:, :, 0] = start_t
    X_t[:, :, -1] = goal_t

    running_costs = torch.zeros(batch_size, device=device, dtype=torch.float32)
    timing = {"model": 0.0, "guidance": 0.0, "posterior": 0.0}

    def _tick():
        if verbose_timing and "cuda" in str(device):
            torch.cuda.synchronize()
        return time.perf_counter()

    model.eval()
    for t in range(T, 0, -1):
        # --- STEP 1: MODEL PREDICTION ---
        t0 = _tick()
        X_input = X_t.float()
        with torch.no_grad():
            epsilon = model(X_input, time_inputs[t:t + 1])
        t1 = _tick()

        # noise for the posterior step
        if noise_source == "numpy":
            z_np = np.random.multivariate_normal(mean=np.zeros(traj_len), cov=np.eye(traj_len),
                                                 size=(batch_size, num_channels))
            z_np[np.where(t == 1), :, :] = 0           # same statement as the original
            z = torch.as_tensor(z_np, device=device)
        elif t == 1:
            z = torch.zeros((batch_size, num_channels, traj_len), device=device, dtype=torch.float64)
        else:
            z = torch.randn((batch_size, num_channels, traj_len), device=device, dtype=torch.float64)

        X_prev = p_sample_using_posterior_torch(diffuser, X_t, t, epsilon, z)    # float64
        t2 = _tick()

        # --- STEP 2: GRADIENT GUIDANCE, one cost per particle group ---
        if t <= start_step:
            alpha_bar_t = float(diffuser.alpha_bar[t - 1])
            beta_bar_t = 1 - alpha_bar_t
            with torch.no_grad():
                X0_hat = (X_input - np.sqrt(beta_bar_t) * epsilon) / np.sqrt(alpha_bar_t)

            X0_leaf = X0_hat.detach().clone().requires_grad_(True)
            t_cost = t if cost_step == "current" else 0
            X0_eval = (_with_true_endpoints(X0_leaf, start_t, goal_t)
                       if (not original_cost and cost_type == "configured") else X0_leaf)
            link_min, link_max = guide_list[0].get_robot_geometry(X0_eval)       # FK once, all particles
            grad_target = 0.
            for g, rows in enumerate(group_rows):
                if len(rows) == 0:
                    continue
                if original_cost:
                    o_min, o_max = group_boxes[g]
                    vol = guide_list[g]._overlap_volumes(link_min[rows], link_max[rows], o_min, o_max)
                else:
                    vol = guide_list[g].cost_from_geometry(link_min[rows], link_max[rows], t_cost, cost_type)
                grad_target = grad_target + vol.reshape(len(rows), -1).sum(dim=1).sum()
            grad = torch.autograd.grad(outputs=grad_target, inputs=X0_leaf,
                                       retain_graph=False, allow_unused=True)[0]
            if grad is not None:
                scale = schedule_t[:, t - 1].view(-1, 1, 1)                        # (b, 1, 1) float64
                X_prev[:, :, 1:-1] -= scale * grad[:, :, 1:-1].double()

            if t == 1:   # selection cost: the method's cost (sum over guides) on x0_hat, as in the method
                with torch.no_grad():
                    if original_cost:
                        _, running_costs = hybrid_total_cost(guides, groups, X0_hat, batch_size)
                    else:
                        _, running_costs = hybrid_total_cost(
                            guides, groups, X0_eval.detach(), batch_size, t_cost=t_cost, cost_type=cost_type)
        t3 = _tick()

        # --- STEP 3: WRAP UP ---
        X_t = X_prev
        if condition:
            X_t[:, :, 0] = start_t
            X_t[:, :, -1] = goal_t

        if verbose_timing:
            timing["model"] += t1 - t0
            timing["posterior"] += t2 - t1
            timing["guidance"] += t3 - t2

    if verbose_timing:
        total = sum(timing.values())
        print("denoise timing: " + " | ".join(
            f"{k} {v:.2f}s ({100 * v / max(total, 1e-9):.0f}%)" for k, v in timing.items()))

    return X_t.cpu().numpy(), running_costs.cpu().numpy()


# ---------------------------------------------------------------------------
# Verification against the original numpy loop
# ---------------------------------------------------------------------------
def _verdict(max_abs, scale):
    rel = max_abs / max(scale, 1e-12)
    if max_abs == 0:
        return "PASS (bit-identical)", rel
    if rel <= 1e-6:
        return "PASS (rounding level)", rel
    return "FAIL", rel


def compare_with_original(diffuser, seed, **kwargs):
    """Staged check of the GPU loop against the original loop.
    kwargs = the arguments of denoise_gradient_only_siu (model, guides, ...).
      0. one guidance step: cost and gradient vs _calculate_total_costs_x0_hybrid
      1. full run WITHOUT guidance (start_step=0): model + noise + posterior
      2. full run WITH guidance: everything
    Stages 0-2 should all be bit-identical. Stage 3 only times torch noise."""
    def _sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def _np(x):
        return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)

    def _run(fn, **kw):
        np.random.seed(seed)
        torch.manual_seed(seed)
        _sync()
        t0 = time.perf_counter()
        x, c = fn(**kw)
        _sync()
        return _np(x), _np(c), time.perf_counter() - t0

    guides, b = kwargs["guides"], kwargs["batch_size"]
    guide_list = guides if isinstance(guides, (list, tuple)) else [guides]
    lines, all_pass = [], True

    # --- stage 0: one guidance step ---
    torch.manual_seed(seed)
    X0 = torch.randn(b, kwargs["num_channels"], kwargs["traj_len"], device=diffuser.device)
    xa = X0.clone().requires_grad_(True)
    ca = diffuser._calculate_total_costs_x0_hybrid(guides, xa, b)
    ga = torch.autograd.grad(ca.sum(), xa)[0]
    groups = group_guides(guides)
    xb = X0.clone().requires_grad_(True)
    tgt, cb = hybrid_total_cost(guides, groups, xb, b)
    gb = torch.autograd.grad(tgt.sum(), xb)[0]
    for name, a, c in (("cost", ca, cb), ("gradient", ga, gb)):
        a, c = _np(a).astype(np.float64), _np(c).astype(np.float64)
        v, rel = _verdict(np.abs(a - c).max(), np.abs(a).max())
        all_pass &= not v.startswith("FAIL")
        lines.append(f"  0. one guidance step, {name:9s}: {v:22s} rel.err {rel:.1e}")

    # --- stages 1 and 2: full runs, same seed, numpy noise ---
    def gpu(**kw):
        return denoise_gradient_only_siu_gpu(diffuser, noise_source="numpy", **kw)

    times = {}
    for stage, label, kw in ((1, "no guidance  ", dict(kwargs, start_step=0)),
                             (2, "with guidance", kwargs)):
        ox, oc, t_old = _run(diffuser.denoise_gradient_only_siu, **kw)
        nx, nc, t_new = _run(gpu, **kw)
        times[stage] = (t_old, t_new)
        dx = np.abs(ox - nx)
        v, rel = _verdict(dx.max(), np.abs(ox).max())
        all_pass &= not v.startswith("FAIL")
        lines.append(f"  {stage}. full run, {label}  : {v:22s} max |diff| {dx.max():.1e} rad, "
                     f"{100 * np.mean(dx.max(axis=(1, 2)) > 1e-6):.1f}% of particles > 1e-6 rad")
        if stage == 2:
            vc, relc = _verdict(np.abs(oc - nc).max(), np.abs(oc).max())
            all_pass &= not vc.startswith("FAIL")
            lines.append(f"     final costs             : {vc:22s} rel.err {relc:.1e}")

    # --- stage 3: timing with torch noise ---
    def gpu_torch(**kw):
        return denoise_gradient_only_siu_gpu(diffuser, noise_source="torch", verbose_timing=True, **kw)

    _, _, t_torch = _run(gpu_torch, **kwargs)

    print("=" * 78)
    print(f"GPU loop vs original loop (seed {seed}, {len(guide_list)} guides in "
          f"{len(groups) if groups is not None else '?'} obstacle group(s))")
    print("\n".join(lines))
    print(f"  time with guidance: original {times[2][0]:.1f}s | GPU numpy noise {times[2][1]:.1f}s | "
          f"GPU torch noise {t_torch:.1f}s")
    print("  RESULT:", "PASS" if all_pass else "FAIL -- send me these lines")
    print("=" * 78)
    return all_pass