# Spike Vis

Open-source spiking-network workbench: edit NIR models visually, simulate them in the browser, and run the same model on real neuromorphic frameworks (Norse, snnTorch, Sinabs, SpikingJelly, Rockpool, Nengo, Brian2, Spyx, BrainPy, jaxsnn, SpiNNaker2) through a local service, with every backend aligned to the same semantics. MIT licensed.

Opening a file picks the matching view automatically by extension.

![NIR editor with the simulation panel: backend list, run controls and cross-backend comparison](docs/screenshot-hero.jpg)

Online demo: https://mini-mind.github.io/spikevis/

## Why

NIR defines a network's structure and parameters, but not how it behaves at run time. Each framework discretizes the equations its own way and uses its own units and reset rules, so the same file can behave differently — or silently wrongly — on every backend. Spike Vis makes that visible and reproducible: one model, one input, every framework, side by side.

## Capabilities

| Module | What it does | Status |
|---|---|---|
| NIR editor | Drag-and-drop node palette, weight heatmaps, channel pruning, subgraph grouping, lossless read/write, compatibility report and per-framework loading snippets | Available |
| In-browser simulation | Reference engine (exact exponential solution, Web Worker), spike raster and membrane-potential probes, NIRData import/export, TSV download, export to NWB | Available |
| Local simulation service | `spikevis-server`: runs the model on installed frameworks, checks loadability, compares every backend against the reference | Available |
| ONNX import | BatchNorm folding, ReLU mapping (Threshold / LIF / IF firing-rate conversion), optional MaxPool replacement | Available |
| EDF / EDF+ / BDF | Multi-channel EEG waveform viewing and event annotation, TSV export | Companion tool |
| NWB | Spike raster viewing, unit labeling, phy-compatible export, recorded spikes usable as a simulation stimulus | Companion tool |

## Every backend speaks the same semantics

The service aligns each framework to one definition before running: the requested step size is honored, time constants are converted from seconds to steps, input resistance, leak and reset potential are applied, at most one spike per step, strict threshold, membrane potential reported in NIR units. Neurons are always computed by the framework's own neuron classes; if a framework cannot express a node, it is reported as unsupported rather than run with wrong numbers. What remains different is the one thing that is genuinely the framework's: how it discretizes the equations.

One LIF neuron (time constant 20 ms, constant current 1.5, threshold 1, step 1 ms):

| Discretization | Backends | First-step potential | First spike |
|---|---|---|---|
| Exact exponential solution | Reference engine, Sinabs, Rockpool, Nengo | 0.0732 | step 22 |
| Explicit Euler | Norse, snnTorch, SpikingJelly, Brian2, Spyx, BrainPy | 0.0750 | step 22 |

The same spiking decoder (trained in SpikingJelly, exported to NIR, 180 held-out EEGMMIDB trials), run on every backend that supports its node types:

| Backend | Accuracy | Spike count in the first spiking layer |
|---|---|---|
| Reference engine, Norse, snnTorch, Sinabs, SpikingJelly | 0.667 | 4,458,502 — identical on all five |

Halving the step size to 0.5 ms halves the first-step potential and doubles the time to first spike on every backend; the alignment test suite fails if any backend drops the input-resistance term.

Not connected: Lava and Lava-DL (no official NIR entry point, upstream archived) and hxtorch (needs a proprietary toolchain). jaxsnn and SpiNNaker2 accept only restricted graph shapes (homogeneous layers / binary input), which the compatibility check reports per model.

## EEG decoding benchmarks

Cross-subject splits, mean ± std over 6 random seeds, produced by the scripts in [server/scripts/eeg/README.md](server/scripts/eeg/README.md) (Chinese):

| Route | EEGMMIDB, 109 subjects (4,918 trials) | OpenBMI public validation set (1,728 trials) |
|---|---|---|
| Classic FBCSP | 0.639 ± 0.023 | 0.685 |
| EEGNet converted to IF neurons (firing-rate) | 0.810 ± 0.003 | 0.706 |
| SpikingJelly, directly trained spiking network | 0.788 ± 0.008 | 0.677 |

Running the exported NIR networks in this tool's reference engine reproduces the training side exactly for the SpikingJelly network (0.792 = 0.792); the EEGNet-to-IF conversion is approximate (0.806 → 0.790). OpenBMI numbers are on the public validation set and are not comparable with challenge results measured on private test sets.

## Quick start

Editing, ONNX import and the reference simulation work in the browser with no setup. To run real frameworks:

1. Install the service (requires [uv](https://docs.astral.sh/uv/)):
   ```bash
   cd server && uv sync                      # main environment: service and most backends
   cd server/envs/brainpy && uv sync         # BrainPy (its jax version conflicts with the main env)
   cd server/envs/spinnaker2 && uv sync      # SpiNNaker2 (upstream pins an older nir)
   ```
2. Build the web app and let the service host it (same origin, token passed automatically):
   ```bash
   pnpm build                                 # repository root, produces dist/
   cd server && uv run spikevis-server --static ../dist
   ```
   The terminal prints a URL that carries the token, like `http://127.0.0.1:8765/spikevis/#token=…`.
3. Open the URL, load a `.nir`, click **Simulation**, pick backends and run. The comparison table lists the per-node deviation of each backend against the browser reference.

Without `--static`, run `uv run spikevis-server` and paste the token into the simulation panel of the hosted web app.

## Companion tools

- **EEG annotation (EDF / EDF+ / BDF / REC)**: lazy-loaded multi-channel waveform browsing, keyboard event marking (`1`/`2`/`3`/`0`), exports `onset_s / duration_s / label` TSV for MNE / EEGLAB / BIDS.
- **Unit review (NWB)**: synchronized unit list and spike raster, keyboard labeling (`good` / `mua` / `noise`), export of a phy-compatible session archive. Recorded spikes can be binned and used directly as a stimulus in the simulation panel.

## Development

Requires Node 22 and pnpm.

```bash
pnpm install
pnpm dev        # http://localhost:5173
pnpm test       # node --test + Python cross-checks against the official nir / onnx / pyedflib libraries
cd server && uv run pytest
pnpm build
```

End-user documentation is in the in-app **Docs** dialog. The internal development guide is not part of the repository.

## License

MIT, see [LICENSE](LICENSE).

[中文说明](README.zh-CN.md)
