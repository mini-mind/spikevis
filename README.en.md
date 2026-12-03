# Spike Vis

Open-source spiking-network workbench: edit NIR models visually, simulate them in the browser, and run the same model on real neuromorphic frameworks (Norse, snnTorch, Sinabs, SpikingJelly, Rockpool, Nengo, Brian2, Spyx, BrainPy, jaxsnn, SpiNNaker2) through a local service, with every backend aligned to the same semantics. MIT licensed.

Opening a file picks the matching view automatically by extension.

![NIR editor with the simulation panel: backend list, run controls and cross-backend comparison](docs/screenshot-hero.jpg)

Online demo (view, edit and simulate in the browser; comparing frameworks needs the Docker image): https://mini-mind.github.io/spikevis/

## Why

NIR defines a network's structure and parameters, but not how it behaves at run time. Each framework discretizes the equations its own way and uses its own units and reset rules, so the same file can behave differently — or silently wrongly — on every backend. Spike Vis makes that visible and reproducible: one model, one input, every framework, side by side.

## Capabilities

| Module | What it does | Status |
|---|---|---|
| NIR editor | Drag-and-drop node palette, weight heatmaps, channel pruning, subgraph grouping, lossless read/write, compatibility report and per-framework loading snippets | Available |
| In-browser simulation | Reference engine (exact exponential solution, Web Worker), spike raster and membrane-potential probes, NIRData import/export, TSV download, export to NWB | Available |
| Local simulation service | `spikevis-server`: runs the model on installed frameworks, checks loadability, compares every backend against the reference | Available |
| ONNX import | BatchNorm folding, ReLU mapping (Threshold / LIF / IF firing-rate conversion), optional MaxPool replacement | Available |
| EDF / EDF+ / BDF | Multi-channel EEG waveform viewing (zero-phase bandpass and 50/60 Hz notch, display only), event annotation, TSV import and export | Companion tool |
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

Full support matrix (which backend accepts which node type, and how it is integrated), regenerated from measurements by [server/scripts/dump_backend_matrix.py](server/scripts/dump_backend_matrix.py):

| Backend | Integration | Discretization | LIF | LI | IF | I | CubaLIF | CubaLI | Lin | Aff | C1d | C2d | AvgP | SumP | Flat | Scale | Thr | Dly | Limitations |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Reference | mapped | exact exp | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Pure-numpy reference implementation, frozen semantics. |
| Norse | official | explicit Euler | Y | – | Y | – | Y | – | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Norse neuron cells (LIFBoxCell / IAFCell / LIBoxCell) aligned to NIR semantics at the requested dt; explicit Euler. |
| snnTorch | official | explicit Euler | Y | – | Y | – | Y | – | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | snnTorch Leaky / Synaptic aligned to NIR semantics at the requested dt; explicit Euler; requires dt <= tau. |
| Sinabs | official | exact exp | Y | Y | Y | – | – | – | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | sinabs LIF / IAF / ExpLeak aligned to NIR semantics (tau in steps, single-spike hard reset); exact exponential solution. |
| SpikingJelly | official | explicit Euler | Y | – | Y | – | Y | – | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | SpikingJelly LIFNode / IFNode / CUBALIFNode aligned to NIR semantics; explicit Euler (decay = 1 - dt/tau); taus, threshold and reset must be uniform and tau > dt. |
| Lava-DL | placeholder | — | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | Placeholder: upstream archived, no stable official NIR entry point. (not installed) |
| Lava | placeholder | — | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | Placeholder: lava-nc has no official NIR import entry. (not installed) |
| Brian2 | mapped | explicit Euler | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Mapped by the simulation service: neurons integrated by Brian2's own Euler solver (differs from the exact solution); stateless nodes routed through numpy. |
| Rockpool | official | exact exp | Y | – | – | – | Y | – | Y | Y | – | – | – | – | – | – | – | – | Rockpool LIFNeuronTorch / LIFTorch / LinearTorch aligned to NIR semantics; exact exponential solution; supports Linear / Affine / LIF / CubaLIF only. |
| Nengo | mapped | exact exp | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Custom adapter (no official NIR entry): neurons via a Nengo NeuronType with the exact exponential solution; closest to the reference. |
| Spyx | official | explicit Euler | Y | Y | Y | – | Y | – | Y | Y | – | Y | – | Y | Y | – | – | – | spyx.nn LIF / IF / LI / CuBaLIF (jax/haiku) aligned to NIR semantics; explicit Euler; single-input linear chains only. |
| BrainPy | external env | explicit Euler | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Mapped by the simulation service: neurons integrated by BrainPy's own fixed Euler solver (O(dt) deviation from the exact solution); runs in a separate-environment subprocess. |
| SpiNNaker2 | external env | fixed-point | Y* | – | Y* | – | Y* | – | Y* | Y* | – | Y* | – | Y* | Y* | – | – | – | SpiNNaker2 chip semantics (fixed-point weights, pulse-only input, exponential integration); restricted graph shapes; runs in a separate-environment subprocess. |
| jaxsnn | official | event-driven | – | – | – | – | Y* | – | Y* | – | – | – | – | – | – | – | – | – | Event-driven (exact solution between events); homogeneous Input/Linear/CubaLIF graphs only (r=1, w_in=1, tau_mem/tau_syn in {1,2}); pulse-only input. |

Y = supported, Y* = supported with conditions, – = not supported. hxtorch is not connected (needs a proprietary toolchain). Generated by server/scripts/dump_backend_matrix.py: a minimal graph per node type is checked against every backend via check().

## EEG decoding benchmarks

Cross-subject splits, mean ± std over 6 random seeds, produced by the scripts in [server/scripts/eeg/README.md](server/scripts/eeg/README.md) (Chinese):

| Route | EEGMMIDB, 109 subjects (4,918 trials) | OpenBMI public validation set (1,728 trials) |
|---|---|---|
| Classic FBCSP | 0.639 ± 0.023 | 0.685 |
| EEGNet converted to IF neurons (firing-rate) | 0.810 ± 0.003 | 0.706 |
| SpikingJelly, directly trained spiking network | 0.788 ± 0.008 | 0.677 |

Running the exported NIR networks in this tool's reference engine reproduces the training side exactly for the SpikingJelly network (0.792 = 0.792); the EEGNet-to-IF conversion is approximate (0.806 → 0.790). OpenBMI numbers are on the public validation set and are not comparable with challenge results measured on private test sets.

## Quick start

The web app, the simulation service and every runnable backend ship as one Docker image:

```bash
git clone https://github.com/mini-mind/spikevis && cd spikevis
docker build -t spikevis .
docker run --rm -p 8765:8765 spikevis
```

Open `http://127.0.0.1:8765/spikevis/` — no token, no setup. The page connects to the service in the same container by itself: load a `.nir`, click **Run on selected**, pick backends. The comparison table lists the per-node deviation of each backend against the browser reference.

To run from source instead: `pnpm build`, then `cd server && uv sync && uv run spikevis-server --static ../dist`.

## Companion tools

- **EEG annotation (EDF / EDF+ / BDF / REC)**: lazy-loaded multi-channel waveform browsing, keyboard event marking (`1`/`2`/`3`/`0`), exports `onset_s / duration_s / label` TSV for MNE / EEGLAB / BIDS, and imports TSV back (including BIDS `events.tsv`) to merge with or replace existing annotations. While viewing, a zero-phase bandpass and a mains notch can be switched on; they affect the display only, never the raw data or the exported annotations.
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

[中文说明（主页）](README.md)
