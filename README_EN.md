# Spike Vis

A neurophysiology and brain-inspired workbench that runs entirely in the browser. Intracortical spike recordings, scalp EEG, and spiking neural network models all open, inspect, annotate, and edit in one place. Everything is parsed locally in your browser — your data never leaves your machine. Open source under the MIT license.

Opening a file picks the matching view automatically by extension; no manual switching.

## Capability matrix

| Format | Capability | Status |
|---|---|---|
| EDF / EDF+ / BDF | Multi-channel waveform viewing and event annotation, TSV export | Available |
| NWB | Spike raster viewing and unit labeling, phy-compatible export | Available |
| NIR | Network viewing and precise editing, lossless read/write | Available |
| ONNX | Model import, auto-converted into the NIR editor | Available |
| BrainVision · SNIRF/fNIRS · NeuroML and more | Additional acquisition and exchange formats | In development |

![Data labeling view: unit list, spike raster, and label sidebar](docs/screenshot-nwb.png)

![EEG waveform view: stacked channels and the events panel](docs/screenshot-eeg.png)

Online: https://mini-mind.github.io/spikevis/

中文版本：[README.md](README.md)

## The four modes

### EEG waveform viewing and annotation

- Open .edf / .bdf (including the legacy .rec extension); channels stack in rows and scroll together.
- Time-window zoom ("seconds per screen") and sensitivity control (µV/div); optional negative-up display following the clinical convention.
- EDF+ annotations are shown read-only, visually distinct from your own events.
- Keyboard annotation: `1` = artifact, `2` = spike, `3` = mark, `0` removes the nearest event to the cursor; undo/redo supported.
- Export annotations as TSV (onset_s + label columns, your events only).
- Large files are read window-by-window in a worker; only the visible time window enters memory.

### NWB spike labeling

- Open local NWB files (limits: 500 MB, 2000 units; larger files are rejected with a clear message).
- Spike raster viewing: the unit list and raster scroll together; time-window zooming supported.
- Keyboard labeling: `1` = good, `2` = mua, `3` = noise, `0` = clear; `N` jumps to the next unlabeled unit.
- Undo/redo.
- Export a phy-compatible session archive (zip with 10 files, openable in phy or SpikeInterface, including a unit-id mapping table).

### NIR editor

- Open official `.nir` files; inspect the network structure, node parameters, and inferred input/output shapes.
- Canvas editing: create nodes, connect, disconnect, rename, delete; undo/redo supported.
- Channel pruning: upstream and downstream weights are updated automatically.
- Grouping and subgraphs: group nodes and double-click to edit inside a subgraph.
- Lossless read/write: saved `.nir` files are bit-compatible with the official Python library (nir).

### ONNX import

- Open a `.onnx` model and it is converted straight into the NIR editor.
- ReLU mapping is optional before conversion: threshold units (Threshold) or spiking neurons (LIF, with configurable time constant and threshold voltage).
- Unsupported operators are listed explicitly with reasons; nothing is silently dropped.
- The converted model follows exactly the same pipeline as a native `.nir` file: editing, validation, export.

## Running locally

Requires Node 22.

```bash
pnpm install   # or npm install (the repo pins dependencies with pnpm)
npm run dev
```

Open `http://localhost:5173`. Build and test:

```bash
npm run build
npm test
```

## Documentation

- [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md): development guide — architecture conventions, view routing, validation and export rules, testing, and release process.
- End-user instructions are available in the in-app "Help" menu.

## License

MIT, see [LICENSE](LICENSE).
