"""
dab_physics.py  -  ideal steady-state model of a DAB converter with TPS modulation.

Only published, textbook physics is used:
  * the series inductance L (with series resistance R) sees  vL = vp - n*vs
  * the inductor current is solved exactly, segment by segment, between the
    8 switching edges of one switching period (periodic steady state)
  * zero-voltage switching (ZVS) at each switching edge: the current must flow
    in the right direction AND be large enough to swing the switch output
    capacitances, taking into account the voltage of the other bridge
    (energy method of Lyu et al., IEEE OJPEL 2023). Dead time is assumed long
    enough for the transition to finish.

TPS convention (time in half-period units, one switching period = 2):
  primary   leg A rises at 0,        falls at 1
            leg B rises at D1,       falls at 1+D1      -> vp = V1*(sA - sB)
  secondary leg C rises at D3,       falls at 1+D3
            leg D rises at D3+D2,    falls at 1+D3+D2   -> vs = V2*(sC - sD)
  D1, D2 in [0, 1]  : width of the non-zero part of vp and vs (1 = full square wave)
  D3     in [-1, 1] : shift of the secondary bridge relative to the primary
"""

import math

# ---------------------------------------------------------------------------
# Converter ratings and allowed operating range (edit here if needed)
# ---------------------------------------------------------------------------
CONVERTER = {
    "V1": 800.0,        # input voltage [V]
    "n": 1.7,           # transformer turns ratio (primary : secondary)
    "L": 37.5e-6,       # series inductance, primary side [H]
    "R": 25e-3,         # series resistance, primary side [ohm]
    "fs": 20e3,         # switching frequency [Hz]
    "V2_min": 250.0,    # output voltage range [V]
    "V2_max": 800.0,
    "I_min": 5.0,       # output current range [A]
    "I_max": 122.5,
    # ZVS model (Lyu et al., IEEE Open J. Power Electron., vol. 4, 2023): an edge
    # has ZVS if the inductor current flows the right way and is large enough to
    # swing the switch output capacitances, including the help or hindrance of
    # the other (non-switching) bridge voltage. One constant Coss per switch:
    "Coss_primary": 1.0e-9,    # [F] per switch, primary bridge (CAB320M17XM3
    "Coss_secondary": 1.0e-9,  # [F] per switch, secondary bridge  datasheet: 1.0 nF
                               # at 1000 V; the energy-equivalent value at lower
                               # voltage is larger -> change here if known)
    "I_zvs_floor": 0.0,        # optional extra minimum switch current [A] (0 = model only)
}

LEGS = ("A", "B", "C", "D")


def _states(t, D1, D2, D3):
    """Leg states (1 = upper switch on) at time t (half-period units)."""
    sA = 1 if (t % 2.0) < 1.0 else 0
    sB = 1 if ((t - D1) % 2.0) < 1.0 else 0
    sC = 1 if ((t - D3) % 2.0) < 1.0 else 0
    sD = 1 if ((t - D3 - D2) % 2.0) < 1.0 else 0
    return sA, sB, sC, sD


def _edge_list(D1, D2, D3):
    """The 8 switching edges: (time in [0,2), leg, +1 rising / -1 falling)."""
    raw = [(0.0, "A", +1), (1.0, "A", -1),
           (D1, "B", +1), (1.0 + D1, "B", -1),
           (D3, "C", +1), (1.0 + D3, "C", -1),
           (D3 + D2, "D", +1), (1.0 + D3 + D2, "D", -1)]
    return [(t % 2.0, leg, d) for (t, leg, d) in raw]


def evaluate(D1, D2, D3, V2, conv=CONVERTER, zvs_min_current=None, waveform=False):
    """
    Evaluate one TPS operating point.

    Returns a dict with output current/power, RMS and peak inductor current,
    conduction loss in R, input power, the ZVS result for each of the 8 edges,
    and (optionally) the inductor-current waveform at the breakpoints.
    zvs_min_current: optional extra minimum switch current [A] for ZVS
                     (None -> conv["I_zvs_floor"], normally 0).
    """
    V1, n, L, R, fs = conv["V1"], conv["n"], conv["L"], conv["R"], conv["fs"]
    D1 = min(max(float(D1), 0.0), 1.0)
    D2 = min(max(float(D2), 0.0), 1.0)
    D3 = float(D3)
    Th = 1.0 / (2.0 * fs)                     # half period [s]

    edges = _edge_list(D1, D2, D3)
    # breakpoints over the first half period [0, 1]; the second half is the
    # mirror image (vp and vs are half-wave symmetric, so iL(t+1) = -iL(t))
    pts = sorted(set([0.0, 1.0] + [t for (t, _, _) in edges if t < 1.0]
                     + [t - 1.0 for (t, _, _) in edges if t >= 1.0]))
    pts = [p for p in pts if 0.0 <= p <= 1.0]

    # affine map over each segment: i_end = a*i_start + b  (exact RL solution)
    segs = []
    for k in range(len(pts) - 1):
        ta, tb = pts[k], pts[k + 1]
        dt = (tb - ta) * Th
        if dt <= 0.0:
            continue
        sA, sB, sC, sD = _states(0.5 * (ta + tb), D1, D2, D3)
        vp = V1 * (sA - sB)
        vs = V2 * (sC - sD)
        vL = vp - n * vs
        x = R * dt / L
        if x > 1e-9:
            om = -math.expm1(-x)                   # 1 - exp(-x)
            a = 1.0 - om
            b = (vL / R) * om
            # inside the segment i(t) = i_a + (i_b - i_a)*g, g rising 0 -> 1
            # (exponential, not straight); exact averages of g and g^2:
            om2 = -math.expm1(-2.0 * x)            # 1 - exp(-2x)
            g1 = (x - om) / (x * om)
            g2 = (x - 2.0 * om + 0.5 * om2) / (x * om * om)
        else:
            a, b = 1.0, vL * dt / L
            g1, g2 = 0.5, 1.0 / 3.0
        segs.append((ta, tb, dt, a, b, sA - sB, sC - sD, g1, g2))

    # periodic steady state with half-wave symmetry: i(1) = -i(0)
    A_tot, B_tot = 1.0, 0.0
    for seg in segs:
        a, b = seg[3], seg[4]
        A_tot, B_tot = a * A_tot, a * B_tot + b
    i0 = -B_tot / (1.0 + A_tot)

    # currents at breakpoints and the exact averages over a half period
    t_pts, i_pts = [0.0], [i0]
    i = i0
    sq = 0.0; p_in = 0.0; i_out = 0.0
    for (ta, tb, dt, a, b, pstate, sstate, g1, g2) in segs:
        i_new = a * i + b
        di = i_new - i
        sq += dt * (i * i + 2.0 * i * di * g1 + di * di * g2)
        mean_i = i + di * g1
        p_in += dt * mean_i * V1 * pstate
        i_out += dt * mean_i * n * sstate
        i = i_new
        t_pts.append(tb); i_pts.append(i)

    Irms = math.sqrt(sq / Th)
    Io = i_out / Th                       # average output (DC-side) current
    P1 = p_in / Th
    P2 = V2 * Io
    Ipk = max(abs(x) for x in i_pts)

    # current at any instant of the full period (piecewise, from breakpoints)
    def i_at(t):
        t = t % 2.0
        sign = 1.0
        if t >= 1.0:
            t -= 1.0
            sign = -1.0
        for k in range(len(t_pts) - 1):
            if t_pts[k] <= t <= t_pts[k + 1] + 1e-15:
                span = t_pts[k + 1] - t_pts[k]
                f = 0.0 if span <= 0 else (t - t_pts[k]) / span
                return sign * (i_pts[k] + f * (i_pts[k + 1] - i_pts[k]))
        return sign * i_pts[-1]

    # ZVS: same rule as evaluate_batch (one implementation, so both always agree)
    zb = _zvs_batch([D1], [D2], [D3], V2, conv,
                    [[i0, -i0, i_at(D1), -i_at(D1), i_at(D3 % 2.0), -i_at(D3 % 2.0),
                      i_at((D3 + D2) % 2.0), -i_at((D3 + D2) % 2.0)]], zvs_min_current)
    times = [0.0, 1.0, D1, 1.0 + D1, D3 % 2.0, (D3 + 1.0) % 2.0,
             (D3 + D2) % 2.0, (D3 + D2 + 1.0) % 2.0]
    names = [("A", "rise"), ("A", "fall"), ("B", "rise"), ("B", "fall"),
             ("C", "rise"), ("C", "fall"), ("D", "rise"), ("D", "fall")]
    zvs_edges = []
    for j in sorted(range(8), key=lambda j: times[j] % 2.0):
        zvs_edges.append({"leg": names[j][0], "edge": names[j][1],
                          "t_halfperiod": round(times[j] % 2.0, 4),
                          "switch_current_A": round(abs(float(zb["leg_current"][0, j])), 2),
                          "required_A": round(float(zb["required"][0, j]), 2),
                          "status": str(zb["status"][0, j]), "zvs": bool(zb["zvs"][0, j])})
    n_zvs = int(zb["zvs"][0].sum())
    n_zcs = int((zb["status"][0] == "partial").sum())

    res = {
        "D1": D1, "D2": D2, "D3": D3, "V2": V2,
        "I_out": Io, "P_out": P2, "P_in": P1,
        "I_rms": Irms, "I_peak": Ipk,
        "P_cond": R * Irms ** 2,
        "zvs_count": n_zvs, "partial_count": n_zcs, "zvs_edges": zvs_edges,
    }
    if waveform:
        tt = t_pts + [1.0 + x for x in t_pts[1:]]
        ii = i_pts + [-x for x in i_pts[1:]]
        res["wave_t_us"] = [x * Th * 1e6 for x in tt]
        res["wave_iL_A"] = ii
    return res


def sps_closed_form_current(d, V2, conv=CONVERTER):
    """Textbook SPS result (lossless): Io = n*V1*d*(1-d) / (2*fs*L), d in half-period units."""
    return conv["n"] * conv["V1"] * d * (1.0 - d) / (2.0 * conv["fs"] * conv["L"])


# ---------------------------------------------------------------------------
# Batch version: the same equations for many candidates at once (numpy).
# Used by the optimizer and the tests; checked against evaluate() in test_dab.py.
# ---------------------------------------------------------------------------
def evaluate_batch(D1, D2, D3, V2, conv=CONVERTER, zvs_min_current=None):
    """
    D1, D2, D3: arrays of equal length. Returns a dict of arrays:
    I_out, P_out, P_in, I_rms, I_peak, P_cond, zvs_count, partial_count,
    leg_current (N x 8, signed current out of the switching leg at each edge),
    edge_rise (8,), zvs (N x 8 bool), required (N x 8, switch current needed for
    ZVS), margin (N x 8, current in the ZVS direction minus the requirement),
    deficit (N, total shortfall of the non-ZVS edges in A).
    Edge order: A rise, A fall, B rise, B fall, C rise, C fall, D rise, D fall.
    """
    import numpy as np
    V1, n, L, R, fs = conv["V1"], conv["n"], conv["L"], conv["R"], conv["fs"]
    D1 = np.clip(np.atleast_1d(np.asarray(D1, float)), 0.0, 1.0)
    D2 = np.clip(np.atleast_1d(np.asarray(D2, float)), 0.0, 1.0)
    D3 = np.atleast_1d(np.asarray(D3, float))
    N = D1.size
    Th = 1.0 / (2.0 * fs)

    c3 = np.mod(D3, 2.0)                 # C rise time in [0, 2)
    c4 = np.mod(D3 + D2, 2.0)            # D rise time in [0, 2)
    q = np.sort(np.stack([np.zeros(N), D1, np.mod(c3, 1.0), np.mod(c4, 1.0),
                          np.ones(N)], axis=1), axis=1)          # N x 5 breakpoints
    ta, tb = q[:, :-1], q[:, 1:]
    dt = (tb - ta) * Th
    tm = 0.5 * (ta + tb)
    sA = (np.mod(tm, 2.0) < 1.0).astype(float)
    sB = (np.mod(tm - D1[:, None], 2.0) < 1.0).astype(float)
    sC = (np.mod(tm - D3[:, None], 2.0) < 1.0).astype(float)
    sD = (np.mod(tm - (D3 + D2)[:, None], 2.0) < 1.0).astype(float)
    ps, ss = sA - sB, sC - sD
    vL = V1 * ps - n * V2 * ss
    x = R * dt / L
    small = x <= 1e-9
    xs = np.where(small, 1.0, x)
    om = -np.expm1(-xs)
    om2 = -np.expm1(-2.0 * xs)
    a = np.where(small, 1.0, 1.0 - om)
    b = np.where(small, vL * dt / L, (vL / R) * om if R > 0 else 0.0)
    g1 = np.where(small, 0.5, (xs - om) / (xs * om))
    g2 = np.where(small, 1.0 / 3.0, (xs - 2.0 * om + 0.5 * om2) / (xs * om * om))

    A_tot = np.ones(N); B_tot = np.zeros(N)
    for k in range(4):
        A_tot, B_tot = a[:, k] * A_tot, a[:, k] * B_tot + b[:, k]
    i0 = -B_tot / (1.0 + A_tot)
    iq = np.empty((N, 5)); iq[:, 0] = i0
    sq = np.zeros(N); pin = np.zeros(N); iout = np.zeros(N)
    for k in range(4):
        i = iq[:, k]
        inew = a[:, k] * i + b[:, k]
        di = inew - i
        sq += dt[:, k] * (i * i + 2.0 * i * di * g1[:, k] + di * di * g2[:, k])
        mi = i + di * g1[:, k]
        pin += dt[:, k] * mi * V1 * ps[:, k]
        iout += dt[:, k] * mi * n * ss[:, k]
        iq[:, k + 1] = inew

    def i_at(tfull):                     # current at a breakpoint time in [0, 2)
        h = np.mod(tfull, 1.0)
        idx = np.argmin(np.abs(q - h[:, None]), axis=1)
        val = iq[np.arange(N), idx]
        return np.where(tfull >= 1.0, -val, val)

    iA = i_at(np.zeros(N))
    iB = i_at(D1)
    iC = i_at(c3)
    iD = i_at(c4)
    il_edge = np.stack([iA, -iA, iB, -iB, iC, -iC, iD, -iD], axis=1)
    zb = _zvs_batch(D1, D2, D3, V2, conv, il_edge, zvs_min_current)

    Irms = np.sqrt(sq / Th)
    Io = iout / Th
    return {"I_out": Io, "P_out": V2 * Io, "P_in": pin / Th,
            "I_rms": Irms, "I_peak": np.abs(iq).max(axis=1), "P_cond": R * Irms ** 2,
            "zvs_count": zb["zvs"].sum(axis=1),
            "partial_count": (zb["status"] == "partial").sum(axis=1),
            "leg_current": zb["leg_current"], "edge_rise": zb["rise"], "zvs": zb["zvs"],
            "required": zb["required"], "margin": zb["margin"], "deficit": zb["deficit"]}


def _zvs_batch(D1, D2, D3, V2, conv, il_edge, floor=None):
    """
    ZVS of the 8 edges (order A rise, A fall, B rise, B fall, C rise, C fall,
    D rise, D fall) from the inductor current at each edge.

    Energy method (Lyu et al. 2023): during a transition the switching bridge
    voltage v moves from v_b to v_a while the other bridge holds v_o (all
    referred to the primary). The inductor and the swung capacitance C_eff form
    a resonant circuit, so the transition completes if
        L * i^2  >=  C_eff * [ (v_a - v_o)^2 - (v_b - v_o)^2 ]
    and the current flows in the right direction. If the right side is <= 0 the
    other bridge drives the transition and any current in the right direction
    is enough. C_eff = 2*Coss for one leg switching (half-bridge transition),
    Coss for both legs switching together (full-bridge reversal: two legs of
    2*Coss in series). Secondary capacitances are referred as Coss/n^2. If the
    other bridge switches at the same instant, the more demanding of its
    before/after voltages is used.
    """
    import numpy as np
    V1, n, L = conv["V1"], conv["n"], conv["L"]
    Cp = conv.get("Coss_primary", 0.0)
    Cs = conv.get("Coss_secondary", 0.0) / n ** 2
    if floor is None:
        floor = conv.get("I_zvs_floor", 0.0)
    D1 = np.atleast_1d(np.asarray(D1, float)); D2 = np.atleast_1d(np.asarray(D2, float))
    D3 = np.atleast_1d(np.asarray(D3, float))
    il_edge = np.asarray(il_edge, float).reshape(-1, 8)
    N = D1.size
    te = np.stack([np.zeros(N), np.ones(N), D1, 1.0 + D1, D3, D3 + 1.0,
                   D3 + D2, D3 + D2 + 1.0], axis=1) % 2.0
    dl = 1e-9

    def st(t):
        return ((np.mod(t, 2.0) < 1.0).astype(float),
                (np.mod(t - D1[:, None], 2.0) < 1.0).astype(float),
                (np.mod(t - D3[:, None], 2.0) < 1.0).astype(float),
                (np.mod(t - (D3 + D2)[:, None], 2.0) < 1.0).astype(float))

    Ab, Bb, Cb, Db = st(te - dl)
    Aa, Ba, Ca, Da = st(te + dl)
    vp_b, vp_a = V1 * (Ab - Bb), V1 * (Aa - Ba)
    vs_b, vs_a = n * V2 * (Cb - Db), n * V2 * (Ca - Da)
    prim = np.array([1, 1, 1, 1, 0, 0, 0, 0], bool)
    full_p = (Ab != Aa) & (Bb != Ba)
    full_s = (Cb != Ca) & (Db != Da)
    v_b = np.where(prim, vp_b, vs_b); v_a = np.where(prim, vp_a, vs_a)
    o_b = np.where(prim, vs_b, vp_b); o_a = np.where(prim, vs_a, vp_a)
    C_eff = np.where(prim, np.where(full_p, Cp, 2 * Cp), np.where(full_s, Cs, 2 * Cs))
    E = C_eff * np.maximum((v_a - o_b) ** 2 - (v_b - o_b) ** 2,
                           (v_a - o_a) ** 2 - (v_b - o_a) ** 2)
    i_req = np.sqrt(np.maximum(E, 0.0) / L)                # inductor current (primary)
    gain = np.array([1, 1, -1, -1, -n, -n, n, n], float)
    rise = np.array([1, 0, 1, 0, 1, 0, 1, 0], bool)
    leg = il_edge * gain                                   # current out of the leg
    req = np.maximum(i_req * np.abs(gain), floor)          # switch current needed
    s_dir = np.where(rise, -leg, leg)                      # current in the ZVS direction
    zvs = s_dir >= req
    status = np.where(zvs, "ZVS", np.where(s_dir > 0, "partial", "hard"))
    margin = s_dir - req
    deficit = np.where(zvs, 0.0, req - s_dir).sum(axis=1)
    return {"leg_current": leg, "required": req, "zvs": zvs, "status": status,
            "margin": margin, "deficit": deficit, "rise": rise}
