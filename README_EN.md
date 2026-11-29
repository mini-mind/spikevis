# Spike Vis

An open-source tool for working with neural data in the browser. All parsing runs locally — your data never leaves your machine.

Two modes are currently available (the view is selected automatically based on the file type):

- **NWB spike labeling**: view spike rasters of NWB electrophysiology recordings, label units manually, and export a phy-compatible session archive.
- **NIR editor**: view and edit NIR (Neuromorphic Intermediate Representation) models with lossless read/write.

![Data labeling view: unit list, spike raster, and label sidebar](docs/screenshot-nwb.png)

Online: https://mini-mind.github.io/spikevis/

中文版本：[README.md](README.md)

## NWB spike labeling

- Open local NWB files (limits: 500 MB, 2000 units; larger files are rejected with a clear message).
- Spike raster viewing: the unit list and raster scroll together; time-window zooming supported.
- Keyboard labeling: `1` = good, `2` = mua, `3` = noise, `0` = clear; `N` jumps to the next unlabeled unit.
- Undo/redo.
- Export a phy-compatible session archive (zip with 10 files, openable in phy or SpikeInterface, including a unit-id mapping table).

## NIR editor

- Open official `.nir` files; inspect the network structure, node parameters, and inferred input/output shapes.
- Canvas editing: create nodes, connect, disconnect, rename, delete; undo/redo supported.
- Channel pruning: upstream and downstream weights are updated automatically.
- Grouping and subgraphs: group nodes and double-click to edit inside a subgraph.
- Lossless read/write: saved `.nir` files are bit-compatible with the official Python library (nir).

## Running locally

Requires Node 22.

```bash
npm install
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
