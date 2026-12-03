"""
dab_web.py  -  DAB-Agent in your browser: a chat window instead of the black terminal.

    pip install gradio          (once)
    python dab_web.py           (opens http://127.0.0.1:7860 in your browser)

Same agent as dab_agent.py: Claude understands the request, and every number is computed on this PC
by dab_physics.py and dab_optimizer.py. The page shows the computed numbers in a grey box before
Claude's explanation, and the waveform plot under it.
"""

import contextlib
import io
import os
import urllib.error

import gradio as gr

import dab_agent as A

MODELS = ["claude-haiku-5-5", "claude-sonnet-5-5"]

EXAMPLES = [
    "500 V output, 20 kW, I want ZVS on all switches.",
    "Lowest peak current at 650 V and 60 A.",
    "Sweep the output from 300 to 700 V in 50 V steps at 40 A. Where is ZVS lost?",
    "Is D1 = 1, D2 = 1, D3 = 0.1 at 450 V soft switching?",
    "Give me a design at 900 V, 10 A.",
]

# ------------------------------------------------------------------ tool wrapper
# The web page always asks for a waveform plot (when the box is ticked) and collects the PNG files,
# so they can be shown in the chat. Everything else is the normal run_tool from dab_agent.py.
_run_tool_original = A.run_tool
_turn = {"plot": True, "files": []}


def _run_tool_web(name, a):
    a = dict(a or {})
    if name in ("design_operating_point", "check_duties") and _turn["plot"]:
        a["plot"] = True
    result = _run_tool_original(name, a)
    f = result.get("plot_file") if isinstance(result, dict) else None
    if f and os.path.exists(f):
        _turn["files"].append(os.path.abspath(f))
    return result


A.run_tool = _run_tool_web          # agent_turn() calls run_tool through the module


# ------------------------------------------------------------------- one message
def _error_text(e):
    if isinstance(e, urllib.error.HTTPError):
        detail = e.read().decode(errors="ignore")
        if e.code == 401:
            return "The API key was refused. Check it, or make a new one in the Console."
        if "credit" in detail.lower():
            return "Your credit balance is too low. Add credit in the Console (Billing)."
        if e.code == 429:
            return "Too many requests right now. Wait a minute and try again."
        return f"The Claude API returned an error {e.code}: {detail}"
    if isinstance(e, urllib.error.URLError):
        return f"Cannot reach the Claude API ({e.reason}). Check the internet connection."
    return f"{type(e).__name__}: {e}"


def respond(text, history, claude_msgs, model, want_plot):
    """history = what the page shows; claude_msgs = the conversation in Claude's format."""
    text = (text or "").strip()
    history = list(history or [])
    claude_msgs = list(claude_msgs or [])
    if not text:
        return "", history, claude_msgs
    history.append({"role": "user", "content": text})
    if not os.environ.get(A.CLAUDE_KEY_VAR, "").strip():
        history.append({"role": "assistant", "content":
                        f"No API key found. Set the environment variable {A.CLAUDE_KEY_VAR} "
                        "(README, step 6), then restart this program from a new terminal."})
        return "", history, claude_msgs

    n0 = len(claude_msgs)
    claude_msgs.append({"role": "user", "content": text})
    _turn["plot"], _turn["files"] = bool(want_plot), []
    log = io.StringIO()
    try:
        with contextlib.redirect_stdout(log):       # catch the tool lines printed by dab_agent.py
            reply = A.agent_turn(model, claude_msgs)
    except Exception as e:
        del claude_msgs[n0:]
        history.append({"role": "assistant", "content": _error_text(e)})
        return "", history, claude_msgs

    computed = "\n".join(l.rstrip() for l in log.getvalue().splitlines()
                         if l.strip() and not l.strip().startswith("plot:"))
    if computed:
        history.append({"role": "assistant",
                        "content": "**Computed on this PC (physics + optimiser):**\n```\n" + computed + "\n```"})
    history.append({"role": "assistant", "content": reply or "(no answer)"})
    for f in _turn["files"]:
        history.append({"role": "assistant", "content": gr.Image(value=f, show_label=False)})
    return "", history, A._trim(claude_msgs)


def reset():
    return [], [], ""


# ---------------------------------------------------------------------- the page
def build():
    try:                                   # Gradio 5 needs type="messages"; Gradio 6 has no 'type'
        chatbot = gr.Chatbot(type="messages", height=600, label="DAB-Agent")
    except TypeError:
        chatbot = gr.Chatbot(height=600, label="DAB-Agent")
    return chatbot


with gr.Blocks(title="DAB-Agent") as demo:
    C = A.CONVERTER
    gr.Markdown(
        "## DAB-Agent: TPS modulation design in plain language\n"
        f"Converter: {C['V1']:g} V input, n = {C['n']:g}, {C['L']*1e6:g} µH, {C['fs']/1e3:g} kHz, "
        f"output {C['V2_min']:g}–{C['V2_max']:g} V, {C['I_min']:g}–{C['I_max']:g} A.  "
        "Claude understands the request; **every number is computed by the physics model and the "
        "optimiser on this PC.**")
    chatbot = build()
    claude_state = gr.State([])
    with gr.Row():
        box = gr.Textbox(placeholder="e.g. 500 V output, 20 kW, ZVS on all switches", scale=8,
                         show_label=False, autofocus=True)
        send = gr.Button("Send", variant="primary", scale=1)
    with gr.Row():
        model = gr.Dropdown(MODELS, value=A.CLAUDE_DEFAULT_MODEL, label="Model", scale=2)
        plot = gr.Checkbox(value=True, label="Show waveform plot", scale=1)
        clear = gr.Button("New conversation", scale=1)
    gr.Examples(EXAMPLES, inputs=box, label="Try one")

    box.submit(respond, [box, chatbot, claude_state, model, plot], [box, chatbot, claude_state])
    send.click(respond, [box, chatbot, claude_state, model, plot], [box, chatbot, claude_state])
    clear.click(reset, None, [chatbot, claude_state, box])


if __name__ == "__main__":
    demo.launch(inbrowser=True, allowed_paths=[os.getcwd()])
