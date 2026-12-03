"""
dab_agent.py  -  DAB-Agent: chat with Claude (over the internet) about TPS modulation of the DAB
converter. Claude only understands your request and explains the answer; every number is computed
on your PC by dab_physics.py and dab_optimizer.py (the PE-GPT idea, Lin et al., IEEE TIE 2025).

  python dab_agent.py                     chat (needs an API key in ANTHROPIC_API_KEY, see README)
  python dab_agent.py --model claude-sonnet-5-5   chat with a stronger (more expensive) model
  python dab_agent.py design --v2 500 --i 40 [--objective rms|peak] [--min-zvs 8] [--plot]
  python dab_agent.py sweep --start 300 --stop 700 --step 50 --i 60
  python dab_agent.py check --v2 500 --d1 0.9 --d2 1 --d3 0.1 [--plot]

The program also prints the tool results as a table, so you always see the exact numbers,
whatever the language model writes.
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

from dab_physics import CONVERTER, evaluate, _states
from dab_optimizer import design, sweep

CLAUDE_URL = "https://api.anthropic.com/v1/messages"
CLAUDE_DEFAULT_MODEL = "claude-haiku-5-5"
CLAUDE_KEY_VAR = "ANTHROPIC_API_KEY"

C = CONVERTER

SYSTEM_PROMPT = f"""You are DAB-Agent, a design assistant for one dual active bridge (DAB) DC-DC converter
with triple phase shift (TPS) modulation.

Converter: input V1 = {C['V1']:g} V, transformer ratio n = {C['n']:g}, series inductance {C['L']*1e6:g} uH,
series resistance {C['R']*1e3:g} mOhm, switching frequency {C['fs']/1e3:g} kHz.
Allowed range: output voltage V2 {C['V2_min']:g}-{C['V2_max']:g} V, output current {C['I_min']:g}-{C['I_max']:g} A.
Voltage ratio M = n*V2/V1 (M = 1 at {C['V1']/C['n']:.1f} V).

Duties (half-period units): D1 = width of the primary bridge voltage pulse (1 = full square wave),
D2 = width of the secondary bridge voltage pulse, D3 = phase shift of the secondary bridge.
ZVS at each of the 8 switching edges: the current must flow in the right direction and be large
enough to swing the switch output capacitances (Coss = {C['Coss_primary']*1e9:g} nF primary,
{C['Coss_secondary']*1e9:g} nF secondary), including the effect of the other bridge's voltage
(energy method, Lyu et al. 2023). "partial" = right direction but not enough current;
"hard" = wrong direction. Dead time is assumed long enough; the only loss modelled is the series resistance.

TOOLS - you must use them for every number. Never calculate or invent numbers yourself.
- design_operating_point: optimise D1, D2, D3 for one output voltage and load.
- sweep_output_voltage: the same over a range of output voltages.
- check_duties: evaluate duties the user gives.
- converter_info: ratings and ranges.

How to translate the request:
- "efficiency", "low conduction loss", "low RMS current"   -> objective "rms" (the default)
- "low current stress", "low peak current"                 -> objective "peak"
- "ZVS on all switches", "full soft switching"            -> min_zvs_edges 8
- "keep most switches soft", "good ZVS"                    -> min_zvs_edges 6
- no ZVS requirement mentioned                            -> min_zvs_edges 0
- load given as power (W or kW): use output_power_kW; as current: use output_current_A.
If the output voltage or the load is missing, ask the user for it before calling a tool.
If the request is outside the allowed range, say so and do not call a tool.

After a tool result, answer briefly (at most about 8 lines): give D1, D2, D3, the delivered current,
RMS and peak inductor current, how many edges have ZVS (and which are not), and compare with the
single-phase-shift reference that the tool returns. Use only numbers from the tool result.
"""

TOOLS = [
    {"name": 'design_operating_point', "description": 'Optimise the TPS duties D1, D2, D3 for one operating point of the DAB.',
     "input_schema": {"type": "object", "properties": {"output_voltage_V": {"type": "number", "description": "output voltage V2 in volts"}, "output_current_A": {"type": "number", "description": "output current in amperes (give this OR power)"}, "output_power_kW": {"type": "number", "description": "output power in kW (give this OR current)"}, "objective": {"type": "string", "enum": ["rms", "peak"], "description": "rms = lowest RMS current (efficiency), peak = lowest peak current (current stress)"}, "min_zvs_edges": {"type": "integer", "description": "minimum number of ZVS edges, 0 to 8"}, "plot": {"type": "boolean", "description": "save a waveform plot as PNG"}}, "required": ["output_voltage_V"]}},
    {"name": 'sweep_output_voltage', "description": 'Optimise the duties at several output voltages for the same load.',
     "input_schema": {"type": "object", "properties": {"start_V": {"type": "number"}, "stop_V": {"type": "number"}, "step_V": {"type": "number", "description": "voltage step, e.g. 25 or 50"}, "output_current_A": {"type": "number"}, "output_power_kW": {"type": "number"}, "objective": {"type": "string", "enum": ["rms", "peak"]}, "min_zvs_edges": {"type": "integer"}}, "required": ["start_V", "stop_V", "step_V"]}},
    {"name": 'check_duties', "description": 'Evaluate given duties D1, D2, D3 at an output voltage (no optimisation).',
     "input_schema": {"type": "object", "properties": {"output_voltage_V": {"type": "number"}, "D1": {"type": "number"}, "D2": {"type": "number"}, "D3": {"type": "number"}, "plot": {"type": "boolean"}}, "required": ["output_voltage_V", "D1", "D2", "D3"]}},
    {"name": 'converter_info', "description": 'Ratings and allowed operating range of the converter.',
     "input_schema": {"type": "object", "properties": {}}},
]


# --------------------------------------------------------------------- helpers
def _num(x):
    if x is None or x == "":
        return None
    if isinstance(x, str):
        x = x.strip().lower().replace("kw", "").replace("w", "").replace("a", "").replace("v", "")
    return float(x)


def _load_args(a):
    """Output current [A] from either current or power arguments."""
    I = _num(a.get("output_current_A"))
    PkW = _num(a.get("output_power_kW"))
    if I is None and PkW is None and a.get("output_power_W") is not None:
        PkW = _num(a.get("output_power_W")) / 1000.0
    return I, (None if PkW is None else PkW * 1000.0)


def _failing_edges(edges):
    return [f"{e['leg']} {e['edge']} ({e['status']}, {e['switch_current_A']} A, "
            f"needs {e['required_A']} A)" for e in edges if not e["zvs"]]


def _summary(r):
    """Compact, rounded version of a design/check result for the LLM."""
    if not r.get("ok", True):
        return {"ok": False, "error": r["error"]}
    out = {
        "V2_V": round(r["V2"], 1),
        "D1": round(r["D1"], 4), "D2": round(r["D2"], 4), "D3": round(r["D3"], 4),
        "output_current_A": round(r["I_out"], 3),
        "output_power_kW": round(r["P_out"] / 1000, 3),
        "inductor_rms_A": round(r["I_rms"], 2),
        "inductor_peak_A": round(r["I_peak"], 2),
        "conduction_loss_W": round(r["P_cond"], 1),
        "zvs_edges": f"{r['zvs_count']} of 8",
        "partial_zvs_edges": r.get("partial_count", 0),
        "edges_without_zvs": _failing_edges(r["zvs_edges"]),
    }
    if "feasible" in r:
        out["requested_current_A"] = round(r["I_requested"], 3)
        out["current_met"] = r["feasible"]
        out["objective"] = r["objective"]
        out["min_zvs_requested"] = r["min_zvs"]
        out["min_zvs_met"] = r["min_zvs_met"]
        s = r["sps_reference"]
        out["single_phase_shift_reference"] = {
            "D3": round(s["D3"], 4), "inductor_rms_A": round(s["I_rms"], 2),
            "inductor_peak_A": round(s["I_peak"], 2), "zvs_edges": f"{s['zvs_count']} of 8"}
    return out


def _print_point(r, title):
    if not r.get("ok", True):
        print(f"  [{title}] ERROR: {r['error']}")
        return
    line = (f"  [{title}] V2 {r['V2']:.1f} V | D1 {r['D1']:.4f}  D2 {r['D2']:.4f}  D3 {r['D3']:+.4f}"
            f" | I_out {r['I_out']:.3f} A | I_rms {r['I_rms']:.2f} A  I_peak {r['I_peak']:.2f} A"
            f" | ZVS {r['zvs_count']}/8")
    print(line)
    if "sps_reference" in r:
        s = r["sps_reference"]
        print(f"  {'':{len(title)+2}} SPS reference: I_rms {s['I_rms']:.2f} A  I_peak {s['I_peak']:.2f} A"
              f"  ZVS {s['zvs_count']}/8   ({r['seconds']:.1f} s)")


def plot_point(V2, D1, D2, D3, fname):
    """Save vp, n*vs and iL over one switching period."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return "matplotlib not installed - no plot (pip install matplotlib)"
    r = evaluate(D1, D2, D3, V2, waveform=True)
    Th_us = 1e6 / (2 * C["fs"])
    ts = [k * 2.0 / 2000 for k in range(2001)]
    vp, vs = [], []
    for t in ts:
        sA, sB, sC, sD = _states(t, D1, D2, D3)
        vp.append(C["V1"] * (sA - sB)); vs.append(C["n"] * V2 * (sC - sD))
    fig, ax = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True)
    ax[0].plot([t * Th_us for t in ts], vp, label="vp (primary bridge)")
    ax[0].plot([t * Th_us for t in ts], vs, "--", label="n*vs (secondary, referred)")
    ax[0].set_ylabel("V"); ax[0].legend(loc="upper right"); ax[0].grid(alpha=0.3)
    ax[1].plot(r["wave_t_us"], r["wave_iL_A"], color="C3")
    ax[1].set_ylabel("iL [A]"); ax[1].set_xlabel("time [us]"); ax[1].grid(alpha=0.3)
    ax[0].set_title(f"V2 {V2:g} V  D1 {D1:.3f}  D2 {D2:.3f}  D3 {D3:+.3f}  |  "
                    f"I_out {r['I_out']:.1f} A  I_rms {r['I_rms']:.1f} A  ZVS {r['zvs_count']}/8")
    fig.tight_layout(); fig.savefig(fname, dpi=120); plt.close(fig)
    return fname


# ----------------------------------------------------------------------- tools
def run_tool(name, a):
    a = a or {}
    if isinstance(a, str):
        a = json.loads(a) if a.strip() else {}
    if name == "converter_info":
        return {k: v for k, v in C.items()}
    if name == "design_operating_point":
        V2 = _num(a.get("output_voltage_V"))
        I, P = _load_args(a)
        if V2 is None or (I is None and P is None):
            return {"ok": False, "error": "need output_voltage_V and a load (output_current_A or output_power_kW)"}
        r = design(V2, I_out=I, P_out=P, objective=a.get("objective") or "rms",
                   min_zvs=int(_num(a.get("min_zvs_edges")) or 0))
        _print_point(r, "design")
        s = _summary(r)
        if r.get("ok") and a.get("plot"):
            s["plot_file"] = plot_point(V2, r["D1"], r["D2"], r["D3"],
                                        f"dab_{V2:g}V_{r['I_requested']:.0f}A.png")
            print(f"  plot: {s['plot_file']}")
        return s
    if name == "sweep_output_voltage":
        I, P = _load_args(a)
        if I is None and P is None:
            return {"ok": False, "error": "need a load (output_current_A or output_power_kW)"}
        res = sweep(_num(a["start_V"]), _num(a["stop_V"]), _num(a["step_V"]), I_out=I, P_out=P,
                    objective=a.get("objective") or "rms",
                    min_zvs=int(_num(a.get("min_zvs_edges")) or 0))
        if not res.get("ok"):
            return res
        for p in res["points"]:
            _print_point(p, "sweep")
        return {"ok": True, "points": [
            {k: v for k, v in _summary(p).items()
             if k in ("ok", "error", "V2_V", "D1", "D2", "D3", "inductor_rms_A",
                      "inductor_peak_A", "zvs_edges", "current_met")}
            for p in res["points"]]}
    if name == "check_duties":
        V2 = _num(a["output_voltage_V"])
        D1, D2, D3 = _num(a["D1"]), _num(a["D2"]), _num(a["D3"])
        r = evaluate(D1, D2, D3, V2)
        _print_point(r, "check")
        s = _summary(r)
        if a.get("plot"):
            s["plot_file"] = plot_point(V2, D1, D2, D3, f"dab_check_{V2:g}V.png")
            print(f"  plot: {s['plot_file']}")
        return s
    return {"ok": False, "error": f"unknown tool {name}"}


# ------------------------------------------------------------------------ chat


def _claude_chat(model, messages):
    key = os.environ.get(CLAUDE_KEY_VAR, "").strip()
    if not key:
        raise RuntimeError(f"no API key: set the environment variable {CLAUDE_KEY_VAR} (see README)")
    body = json.dumps({"model": model, "max_tokens": 1024,
                       "system": SYSTEM_PROMPT, "tools": TOOLS,
                       "messages": messages}).encode()
    req = urllib.request.Request(CLAUDE_URL, data=body, headers={
        "Content-Type": "application/json", "x-api-key": key, "anthropic-version": "2023-06-01"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode())


def agent_turn(model, messages, max_rounds=6):
    """Send the conversation to Claude, run any tool calls on this PC, return the final reply.
    The physics and optimiser still run on this PC;
    only the chat text and the tool results are sent to the API."""
    for _ in range(max_rounds):
        resp = _claude_chat(model, messages)
        blocks = resp.get("content", [])
        messages.append({"role": "assistant", "content": blocks})
        calls = [b for b in blocks if b.get("type") == "tool_use"]
        if not calls:
            return "\n".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()
        results = []
        for c in calls:
            print(f"  -> tool call: {c['name']} {json.dumps(c.get('input', {}))}")
            try:
                result = run_tool(c["name"], c.get("input", {}))
            except Exception as e:                    # report, let the LLM recover
                result = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            results.append({"type": "tool_result", "tool_use_id": c["id"], "content": json.dumps(result)})
        messages.append({"role": "user", "content": results})
    return "(stopped: too many tool calls in one turn)"


def _trim(messages, keep=40):
    """Keep the context small without splitting a tool call from its result:
    cut only in front of a plain text message from the user."""
    if len(messages) <= keep:
        return messages
    for i in range(len(messages) - keep, len(messages)):
        m = messages[i]
        if m["role"] == "user" and isinstance(m["content"], str):
            return messages[i:]
    return messages


def chat(model):
    print("=" * 70)
    print(f" DAB-Agent  |  model: {model}  |  type 'exit' to quit, 'reset' to start over")
    print("=" * 70)
    if not os.environ.get(CLAUDE_KEY_VAR, "").strip():
        print(f"\nNo API key found. Set the environment variable {CLAUDE_KEY_VAR} first (see README).")
        return
    messages = []
    while True:
        try:
            q = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print(); break
        if not q:
            continue
        if q.lower() in ("exit", "quit"):
            break
        if q.lower() == "reset":
            messages = []; print("(conversation cleared)"); continue
        n0 = len(messages)
        messages.append({"role": "user", "content": q})
        t0 = time.time()
        try:
            reply = agent_turn(model, messages)
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="ignore")
            if e.code == 401:
                print("\nThe API key was refused. Check it, or make a new one in the Console.")
            elif "credit" in detail.lower():
                print("\nYour credit balance is too low. Add credit in the Console (Billing).")
            elif e.code == 404 or "not_found" in detail.lower():
                print(f"\nModel '{model}' not found. Try --model claude-sonnet-5-5.\n{detail}")
            elif e.code == 429:
                print("\nToo many requests right now. Wait a minute and try again.")
            else:
                print(f"\nThe Claude API returned an error {e.code}: {detail}")
            del messages[n0:]; continue
        except urllib.error.URLError as e:
            print(f"\nCannot reach the Claude API ({e.reason}). Check the internet connection.")
            del messages[n0:]; continue
        except RuntimeError as e:
            print(f"\n{e}"); del messages[n0:]; continue
        print(f"\nDAB-Agent: {reply}\n  ({time.time() - t0:.0f} s)")
        messages = _trim(messages)


# ------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description="DAB-Agent")
    ap.add_argument("--model", default=CLAUDE_DEFAULT_MODEL,
                    help=f"Claude model name (default {CLAUDE_DEFAULT_MODEL})")
    sub = ap.add_subparsers(dest="cmd")
    d = sub.add_parser("design"); d.add_argument("--v2", type=float, required=True)
    d.add_argument("--i", type=float); d.add_argument("--p", type=float, help="power in kW")
    d.add_argument("--objective", default="rms"); d.add_argument("--min-zvs", type=int, default=0)
    d.add_argument("--plot", action="store_true")
    s = sub.add_parser("sweep")
    for k in ("start", "stop", "step"):
        s.add_argument(f"--{k}", type=float, required=True)
    s.add_argument("--i", type=float); s.add_argument("--p", type=float, help="power in kW")
    s.add_argument("--objective", default="rms"); s.add_argument("--min-zvs", type=int, default=0)
    c = sub.add_parser("check"); c.add_argument("--v2", type=float, required=True)
    for k in ("d1", "d2", "d3"):
        c.add_argument(f"--{k}", type=float, required=True)
    c.add_argument("--plot", action="store_true")
    a = ap.parse_args()

    if a.cmd == "design":
        r = run_tool("design_operating_point", {"output_voltage_V": a.v2, "output_current_A": a.i,
                     "output_power_kW": a.p, "objective": a.objective,
                     "min_zvs_edges": a.min_zvs, "plot": a.plot})
        print(json.dumps(r, indent=2))
    elif a.cmd == "sweep":
        run_tool("sweep_output_voltage", {"start_V": a.start, "stop_V": a.stop, "step_V": a.step,
                 "output_current_A": a.i, "output_power_kW": a.p,
                 "objective": a.objective, "min_zvs_edges": a.min_zvs})
    elif a.cmd == "check":
        r = run_tool("check_duties", {"output_voltage_V": a.v2, "D1": a.d1, "D2": a.d2,
                     "D3": a.d3, "plot": a.plot})
        print(json.dumps(r, indent=2))
    else:
        chat(a.model)


if __name__ == "__main__":
    main()
