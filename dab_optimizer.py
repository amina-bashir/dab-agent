"""
dab_optimizer.py  -  find TPS duties (D1, D2, D3) for a requested operating point.

All three duties are searched together. The requested output current is a
CONSTRAINT (met within a tolerance); among the designs that meet it, the chosen
objective is minimised.

Method (all standard techniques):
  1. coarse scan of the whole (D1, D2, D3) box  -> diverse starting points
  2. epsilon-constrained differential evolution (Takahama & Sakai), several
     independent runs seeded with those points
  3. local refinement of the best distinct designs with SLSQP (scipy): the
     output current is an equality constraint and the ZVS edges that must be
     kept are inequality constraints, so the refinement can move along the thin
     surface on which the current equals the request; a 26-direction pattern
     search is used as a fallback

Designs are ranked lexicographically by
    1. output-current error beyond the tolerance            (must reach 0)
    2. ZVS edges missing below the requested minimum        (0 if met)
    3. distance of the failing edges from ZVS [A]           (guides the search)
    4. objective: I_rms or I_peak (+ optional penalty per hard-switched edge)
"""

import itertools
import math
import time
import numpy as np

from dab_physics import CONVERTER, evaluate_batch

BOUNDS = np.array([[0.0, 1.0],     # D1
                   [0.0, 1.0],     # D2
                   [-1.0, 1.0]])   # D3
LO, HI = BOUNDS[:, 0], BOUNDS[:, 1]
OBJECTIVES = ("rms", "peak")
DIRS = np.array([d for d in itertools.product((-1, 0, 1), repeat=3) if any(d)], float)


def _check_range(V2, I_req, conv):
    msgs = []
    if not (conv["V2_min"] <= V2 <= conv["V2_max"]):
        msgs.append(f"V2 = {V2:g} V is outside the allowed range "
                    f"{conv['V2_min']:g}-{conv['V2_max']:g} V")
    if not (conv["I_min"] <= I_req <= conv["I_max"]):
        msgs.append(f"I_out = {I_req:g} A is outside the allowed range "
                    f"{conv['I_min']:g}-{conv['I_max']:g} A")
    return msgs


class _Problem:
    """Ranking of candidate designs for one request (vectorised)."""

    def __init__(self, V2, I_req, objective, min_zvs, zvs_weight, tol, conv, zvs_min_current):
        self.V2, self.I_req, self.obj = V2, I_req, objective
        self.min_zvs, self.w, self.tol = min_zvs, zvs_weight, tol
        self.conv, self.thr = conv, zvs_min_current

    def keys(self, X):
        """X: (N, 3) -> (N, 4) array of ranking keys (viol, short, deficit, obj)."""
        X = np.atleast_2d(X)
        B = evaluate_batch(X[:, 0], X[:, 1], X[:, 2], self.V2, self.conv, self.thr)
        viol = np.maximum(0.0, np.abs(B["I_out"] - self.I_req) - self.tol)
        short = np.maximum(0, self.min_zvs - B["zvs_count"]).astype(float)
        deficit = np.where(short > 0, B["deficit"], 0.0)
        metric = B["I_rms"] if self.obj == "rms" else B["I_peak"]
        obj = metric + self.w * (8 - B["zvs_count"])
        return np.stack([viol, short, deficit, obj], axis=1)


def _lex_le(a, b):
    """Row-wise lexicographic a <= b for (N, k) arrays."""
    res = np.ones(a.shape[0], bool)
    decided = np.zeros(a.shape[0], bool)
    for j in range(a.shape[1]):
        lt, gt = a[:, j] < b[:, j], a[:, j] > b[:, j]
        res = np.where(~decided & gt, False, res)
        decided |= lt | gt
    return res


def _eps_le(a, b, eps):
    """epsilon-constrained comparison: current errors <= eps count as met."""
    both_ok = (a[:, 0] <= eps) & (b[:, 0] <= eps)
    rest = _lex_le(a[:, 1:], b[:, 1:])
    by_viol = np.where(a[:, 0] != b[:, 0], a[:, 0] <= b[:, 0], rest)
    return np.where(both_ok, rest, by_viol)


def _best_index(K):
    return int(np.lexsort((K[:, 3], K[:, 2], K[:, 1], K[:, 0]))[0])


def sps_baseline(V2, I_req, conv=CONVERTER):
    """Single phase shift (D1 = D2 = 1) that delivers I_req - textbook reference."""
    lo, hi = 0.0, 0.5
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if evaluate_batch([1.0], [1.0], [mid], V2, conv)["I_out"][0] < I_req:
            lo = mid
        else:
            hi = mid
    d3 = 0.5 * (lo + hi)
    B = evaluate_batch([1.0], [1.0], [d3], V2, conv)
    return {"D3": d3, "I_rms": float(B["I_rms"][0]), "I_peak": float(B["I_peak"][0]),
            "zvs_count": int(B["zvs_count"][0])}


def _coarse_seeds(prob, n_seeds=30, step=0.025, band=0.05):
    """Scan the whole box; return diverse good designs within `band` of the current."""
    g12 = np.arange(step, 1.0 + 1e-9, step)
    g3 = np.arange(-1.0, 1.0 + 1e-9, step)
    X = np.array(np.meshgrid(g12, g12, g3, indexing="ij")).reshape(3, -1).T
    K = prob.keys(X)
    B_err = K[:, 0]
    near = B_err <= band * prob.I_req
    if near.sum() < n_seeds:
        near = np.argsort(B_err)[: 20 * n_seeds]
        Xn, Kn = X[near], K[near]
    else:
        Xn, Kn = X[near], K[near]
    seeds = []
    # half ranked with the ZVS requirement, half by the objective alone (the best
    # designs often sit right next to the ZVS boundary, where the coarse grid
    # points just miss ZVS)
    for order, quota in ((np.lexsort((Kn[:, 3], Kn[:, 2], Kn[:, 1])), n_seeds // 2),
                         (np.argsort(Kn[:, 3]), n_seeds)):
        for idx in order:
            if len(seeds) >= quota:
                break
            x = Xn[idx]
            if all(np.max(np.abs(x - s)) > 2.5 * step for s in seeds):
                seeds.append(x)
    return np.array(seeds)


def _de_run(prob, rng, start, pop=60, max_gen=250):
    """One epsilon-constrained DE run (current-to-best/1/bin), vectorised."""
    P = LO + rng.random((pop, 3)) * (HI - LO)
    m = min(len(start), pop // 2)
    P[:m] = start[:m]
    K = prob.keys(P)
    eps0 = float(np.quantile(K[:, 0], 0.5))
    cut = int(0.6 * max_gen)
    a = _best_index(K)
    arch_x, arch_k = P[a].copy(), K[a].copy()
    for gen in range(max_gen):
        eps = eps0 * (1.0 - gen / cut) ** 3 if gen < cut else 0.0
        # best under the current epsilon rule
        okm = K[:, 0] <= eps
        if okm.any():
            idx = np.nonzero(okm)[0]
            b = int(idx[np.lexsort((K[idx, 3], K[idx, 2], K[idx, 1]))[0]])
        else:
            b = _best_index(K)
        # two distinct partners per individual, both different from it
        s1 = rng.integers(1, pop, pop)
        s2 = rng.integers(1, pop - 1, pop)
        s2 = s2 + (s2 >= s1)
        ar = np.arange(pop)
        r = np.stack([(ar + s1) % pop, (ar + s2) % pop], axis=1)
        F = rng.uniform(0.5, 0.9, (pop, 1))
        V = P + F * (P[b] - P) + F * (P[r[:, 0]] - P[r[:, 1]])
        mask = rng.random((pop, 3)) < 0.9
        mask[np.arange(pop), rng.integers(0, 3, pop)] = True
        U = np.where(mask, V, P)
        U = np.where(U < LO, LO + rng.random((pop, 3)) * (P - LO), U)
        U = np.where(U > HI, HI - rng.random((pop, 3)) * (HI - P), U)
        KU = prob.keys(U)
        acc = _eps_le(KU, K, eps)
        P[acc], K[acc] = U[acc], KU[acc]
        a = _best_index(KU)
        if _lex_le(KU[a:a + 1], arch_k[None])[0]:
            arch_x, arch_k = U[a].copy(), KU[a].copy()
    return P, K, arch_x, arch_k


def _polish(prob, x, kx, step=0.02, min_step=1e-6, max_iter=300):
    """Pattern search over all 26 axis + diagonal directions (capped)."""
    x, kx = x.copy(), kx.copy()
    for _ in range(max_iter):
        if step <= min_step:
            break
        Y = np.clip(x + step * DIRS, LO, HI)
        KY = prob.keys(Y)
        j = _best_index(KY)
        if _lex_le(KY[j:j + 1], kx[None])[0] and not np.array_equal(KY[j], kx):
            x, kx = Y[j], KY[j]
        else:
            step *= 0.5
    return x, kx


def _slsqp_polish(prob, x0):
    """Constrained local refinement of one design over (D1, D2, D3)."""
    from scipy.optimize import minimize
    V2, conv, thr, I_req = prob.V2, prob.conv, prob.thr, prob.I_req
    B0 = evaluate_batch([x0[0]], [x0[1]], [x0[2]], V2, conv, thr)
    keep = np.argsort(-B0["margin"][0])[: prob.min_zvs]  # edges that must stay ZVS
    scale = max(I_req, 1.0)

    def ev(x):
        return evaluate_batch([x[0]], [x[1]], [x[2]], V2, conv, thr)

    def f(x):
        B = ev(x)
        return float((B["I_rms"] if prob.obj == "rms" else B["I_peak"])[0]) / scale

    cons = [{"type": "eq", "fun": lambda x: (ev(x)["I_out"][0] - I_req) / scale}]
    if len(keep):
        cons.append({"type": "ineq",
                     "fun": lambda x: (ev(x)["margin"][0][keep] - 1e-3) / scale})
    try:
        res = minimize(f, x0, method="SLSQP", bounds=list(map(tuple, BOUNDS)),
                       constraints=cons, options={"maxiter": 200, "ftol": 1e-10})
        x = np.clip(res.x, LO, HI)
    except Exception:
        return x0, prob.keys(x0[None])[0]
    return x, prob.keys(x[None])[0]


def _distinct_best(PX, PK, n, sep=0.01):
    order = np.lexsort((PK[:, 3], PK[:, 2], PK[:, 1], PK[:, 0]))
    out = []
    for idx in order:
        if all(np.max(np.abs(PX[idx] - PX[s])) > sep for s in out):
            out.append(idx)
            if len(out) >= n:
                break
    return out


def _solve(prob, extra, rng, restarts, n_polish):
    """Coarse scan + several DE runs; returns all candidate designs and their keys."""
    seeds = _coarse_seeds(prob)
    pool_x, pool_k = [], []
    for k in range(max(1, int(restarts))):
        share = seeds[k::max(1, int(restarts))] if len(seeds) else np.empty((0, 3))
        start = np.vstack(extra + [share]) if len(share) else np.vstack(extra)
        P, K, ax, ak = _de_run(prob, rng, start)
        pool_x += [P, ax[None]]
        pool_k += [K, ak[None]]
    if len(seeds):
        pool_x.append(seeds[:n_polish]); pool_k.append(prob.keys(seeds[:n_polish]))
    return np.vstack(pool_x), np.vstack(pool_k)


def design(V2, I_out=None, P_out=None, objective="rms", min_zvs=0,
           zvs_weight=0.0, conv=CONVERTER, zvs_min_current=None,
           seed=0, init=None, restarts=3, n_polish=8):
    """
    Optimise D1, D2, D3 for one operating point.
    Give either I_out [A] or P_out [W] (converted to current with V2).
    objective : "rms"  (lowest RMS inductor current -> lowest conduction loss)
                "peak" (lowest peak inductor current -> lowest current stress)
    min_zvs   : minimum number of ZVS edges required (0-8)
    zvs_weight: extra objective penalty [A] per hard-switched edge (soft preference)
    init      : optional [D1, D2, D3] used as an extra starting point (sweeps use the previous point)
    restarts  : independent differential-evolution runs
    n_polish  : number of distinct best designs that are polished at the end
    """
    t0 = time.time()
    V2 = float(V2)
    if I_out is None and P_out is None:
        return {"ok": False, "error": "give I_out or P_out"}
    I_req = float(I_out) if I_out is not None else float(P_out) / V2
    objective = str(objective).lower()
    if objective not in OBJECTIVES:
        return {"ok": False, "error": f"objective must be one of {OBJECTIVES}"}
    min_zvs = int(max(0, min(8, int(min_zvs))))
    errs = _check_range(V2, I_req, conv)
    if errs:
        return {"ok": False, "error": "; ".join(errs)}
    if zvs_min_current is None:
        zvs_min_current = conv.get("I_zvs_floor", 0.0)

    tol = max(5e-4 * I_req, 0.005)
    prob = _Problem(V2, I_req, objective, min_zvs, float(zvs_weight), tol, conv, zvs_min_current)
    sps = sps_baseline(V2, I_req, conv)
    extra = [np.array([1.0, 1.0, sps["D3"]])]
    if init is not None:
        extra.insert(0, np.clip(np.asarray(init, float), LO, HI))
    rng = np.random.default_rng(seed)

    PX, PK = _solve(prob, extra, rng, restarts, n_polish)
    starts = _distinct_best(PX, PK, n_polish)
    cand = [PX[i] for i in starts]
    if min_zvs > 0:
        # the same search without the ZVS requirement; its best designs are
        # refined again WITH the requirement (see _coarse_seeds for why)
        prob0 = _Problem(V2, I_req, objective, 0, float(zvs_weight), tol, conv, zvs_min_current)
        QX, QK = _solve(prob0, extra, rng, 2, n_polish)
        cand += [QX[i] for i in _distinct_best(QX, QK, n_polish)]

    best_x, best_k = None, None
    for x0 in cand:
        x, kx = _slsqp_polish(prob, x0)
        if kx[0] > 0.0 or kx[1] > 0:                  # SLSQP did not give a valid design:
            x, kx = _polish(prob, x0, prob.keys(x0[None])[0])   # pattern search instead
        if kx[0] == 0.0:                              # short touch-up
            x, kx = _polish(prob, x, kx, step=1e-3, max_iter=60)
        if best_k is None or _lex_le(kx[None], best_k[None])[0]:
            best_x, best_k = x, kx

    r = evaluate_batch([best_x[0]], [best_x[1]], [best_x[2]], V2, conv, zvs_min_current)
    from dab_physics import evaluate
    full = evaluate(best_x[0], best_x[1], best_x[2], V2, conv, zvs_min_current)
    feasible = best_k[0] == 0.0
    return {
        "ok": True,
        "feasible": bool(feasible),
        "V2": V2, "I_requested": I_req, "P_requested": I_req * V2,
        "objective": objective, "min_zvs": min_zvs,
        "D1": float(best_x[0]), "D2": float(best_x[1]), "D3": float(best_x[2]),
        "I_out": full["I_out"], "P_out": full["P_out"], "P_in": full["P_in"],
        "I_rms": full["I_rms"], "I_peak": full["I_peak"], "P_cond": full["P_cond"],
        "zvs_count": full["zvs_count"], "partial_count": full["partial_count"],
        "zvs_edges": full["zvs_edges"],
        "min_zvs_met": full["zvs_count"] >= min_zvs,
        "sps_reference": sps,
        "seconds": time.time() - t0,
    }


def sweep(V2_start, V2_stop, V2_step, I_out=None, P_out=None, **kw):
    """Design a series of output voltages; each point also starts from the previous one."""
    if V2_step <= 0:
        return {"ok": False, "error": "V2_step must be positive"}
    n = int(math.floor((V2_stop - V2_start) / V2_step + 1e-9)) + 1
    if n < 1 or n > 60:
        return {"ok": False, "error": "a sweep must have between 1 and 60 points"}
    pts, prev = [], None
    for k in range(n):
        V2 = V2_start + k * V2_step
        r = design(V2, I_out=I_out, P_out=P_out, init=prev, **kw)
        pts.append(r)
        if r.get("ok"):
            prev = [r["D1"], r["D2"], r["D3"]]
    return {"ok": True, "points": pts}
