# DAB-Agent

**Design the triple-phase-shift (TPS) modulation of a dual active bridge (DAB) converter by asking in plain English.**

> *"Lowest RMS current at 650 V and 60 A, with ZVS on all switches."*

DAB-Agent returns the duties D1, D2, D3, the RMS and peak inductor current, which of the 8 switching edges have zero-voltage switching (ZVS), a comparison with single phase shift (SPS), and the waveforms.

![DAB-Agent](image.png)

## Why

LLMs understand engineering requests well, but cannot be trusted with engineering numbers. DAB-Agent splits the work:

- **The LLM (Claude)** only understands the request and explains the result.
- **Every number** comes from an exact physics model of the converter and an optimiser, running locally in Python. The computed numbers are always shown next to the explanation.

## Example

650 V, 60 A, lowest RMS current, ZVS on all 8 edges (800 V input, n = 1.7, 37.5 µH, 20 kHz):

| | RMS current | Peak current | ZVS |
|---|---|---|---|
| **TPS** | **62.6 A** | **120.2 A** | **8 of 8** |
| SPS | 73.4 A | 140.3 A | 4 of 8 |

## Quick start

```
pip install -r requirements.txt
python dab_web.py
```

Needs a Claude API key in the environment variable `ANTHROPIC_API_KEY` (about $0.001 per request).

## Files

| File | Role |
|---|---|
| `dab_physics.py` | Exact inductor-current solution for any D1, D2, D3: RMS, peak, power, ZVS at each edge |
| `dab_optimizer.py` | Finds the best D1, D2, D3 for the requested load and ZVS |
| `dab_agent.py` | The agent: Claude tool calling, terminal chat |
| `dab_web.py` | The same chat in the browser, with waveform plots |

## Scope

Ideal model: series L-R, conduction loss, ZVS by the energy method. Not included: dead-time dynamics, switching and core losses. A design-exploration tool.

## Author

Amina Bashir, Politecnico di Milano
