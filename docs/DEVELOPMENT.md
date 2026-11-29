# 开发规范（DEVELOPMENT）

本文件是入库的**开发规范**：架构约定、校验与导出规则、测试、发布流程。

两点边界说明：面向使用者的操作说明在应用内"帮助"弹窗（`HelpDialog.vue` + i18n），不落仓库文件；内部资料（调研、判据采数等）存放于 `private/`（不入库），不出现在本文件与仓库内容中。

## 产品与品牌约定

- 产品名 **Spike Vis**（仓库/包名 spikevis）。NIR、NWB 只作为"格式/线"词使用，不得再进入产品名。
- **视图路由约定**：打开/拖拽文件按扩展名自动选择视图线（.nwb→NWB 数据打标；.nir/.json→编辑器；.edf/.bdf/.rec→EEG 波形；.onnx→编辑器（导入对话框，转换成 NIR 文档后走编辑器既有管线）；.h5/.hdf5 内容嗅探 `/units` 或 `/general`），路由判定必须是可单测的纯函数（`src/io/fileRouter.js`，route 常量：`ROUTE_EDITOR`/`ROUTE_NWB`/`ROUTE_EDF`/`ROUTE_SNIFF`）。
- **新增一条视图线的接入方式（route 泛化定版）**：只动三处，不新增硬编码 route 分支——① `src/io/fileRouter.js` 的 `EXTENSION_ROUTES` 加一行（嗅探类格式在 `routeBySniff` 加判定）；② 新页壳组件（`src/components/<线名>/`）；③ `App.vue` 的 `ROUTE_CONFIGS` 加一个条目，`FunctionMenu.vue` 的 `ROUTE_MENUS` 与 `HelpDialog.vue` 的 `ROUTE_HELP_SECTIONS` 各加一个条目组。撤销/重做、全局快捷键、文件装载、菜单历史读数都从 `ROUTE_CONFIGS` 查表分派。
- 用户可见文案一律走 i18n 双语（`src/i18n/locales/{zh,en}.js`），`test/appShell.test.mjs` 的 i18n 节保证两语言 key 对齐；用户可见处不得出现内部术语与内部编号。
- 许可义务：`src/core/nwb/licenses.js` 里的 h5wasm（NIST 声明）与 HDF5 版权文本必须随"关于"页保留，不得移除（h5wasm 许可条款要求保留声明并注明来源）。

## 架构总览

| 模块 | 职责 | 依赖边界 |
|---|---|---|
| `src/core/nir/` | NIR 核心纯函数：读/写（无损）、形状推断（对照官方 nir 1.0.8 移植）、编辑、通道剪枝、成组/解组、校验、历史栈 | 零 Vue、零 h5wasm（h5wasm 走适配器 `backend-h5wasm.js`） |
| `src/core/nwb/` | NWB 数据层：worker + 本地文件整读、DynamicTable 逐列解析、labelStore 快照栈、zipStore/exportPhy（phy 兼容会话包）、sniff 内容嗅探 | 零 Vue（h5wasm 只在 worker 侧引入），整目录可搬迁 |
| `src/core/edf/` | EDF/EDF+/BDF 数据层：头解析、worker 分窗采样（懒加载，整文件不进内存）、EDF+ 注释扫描、eventStore 标注事件栈（快照撤销） | 零 Vue（worker 侧自研字节解析，运行时不依赖 edfcore） |
| `src/core/onnx/` | ONNX 导入层：proto 自解码、算子映射表（`map.js` 单一事实源，导出给 UI 展示支持范围）、图转换、NIR 文档构建与一致性校验 | 零 Vue、零 onnx 官方库（proto 自解码） |
| `src/io/` | 胶水层：nirIO、editorActions、fileRouter（视图路由纯函数）、onnxImport（ONNX 错误码 -> 双语文案） | — |
| `src/components/` | Vue 界面：画布、侧栏、菜单、ONNX 导入对话框（OnnxImportDialog，组件根目录）；`src/components/nwb/` 是 NWB 数据线页壳（NwbView/UnitList/RasterView/LabelPanel）；`src/components/eeg/` 是 EDF 数据线页壳（EegView/WaveView/EventPanel）；编辑器树是 App.vue 内嵌片段 | — |
| `App.vue` | 顶层 route 壳：`route` 取 fileRouter 常量；`ROUTE_CONFIGS` 映射表统一分派页壳挂载、撤销/重做、全局快捷键、文件装载、label-state 分槽读数 | — |

NIR 校验/剪枝/成组的官方库实测依据写在 `src/core/nir/` 对应文件头注释与对数测试注释里，不在本文件展开。

## 格式扩展规则

按"格式分层"决定支持策略：

- 交付层（NWB / 只读分享）：已支持，继续打磨；
- 分拣层（phy / Kilosort / SpikeInterface 会话导入）：下一优先，是现有导出的镜像功能，覆盖全部 Kilosort 用户；
- 采集层（Plexon / Blackrock / Intan 等厂商私有格式）：不自研读取器；是否纳入按用户反馈与需求频率决定，优先倾向接 NeuroConv 转 NWB 的引导。

## 测试（Python 侧用 uv 管理）

JavaScript 测试共 8 个文件，`node --test` 一把全跑（用例数以 `# tests` 计数为准）。2026-11-29 Q1 清理：原 25 个测试文件按域合并成下表 8 个（24 个合并后删除，`edfCrossEdfcore.test.mjs` 原样保留）；用例与断言自旧文件逐字保留，各测试写进 `test/output/` 的对拍产物路径不变。

| 测试文件 | 域 |
|---|---|
| `test/nirRead.test.mjs` | NIR 读 / 往返（roundtrip，落盘对拍产物）/ 形状推断（对照官方 `infer_types`）/ 文档与历史栈 / 校验 |
| `test/nirEdit.test.mjs` | 编辑动作单测 + 端到端编辑（配 `run_e2e_check.py`）+ 子图编辑（配 `run_subgraph_checks.py`） |
| `test/nirTransform.test.mjs` | 通道剪枝 + 成组/解组 + 剪枝成组端到端（配 `run_prune_group_checks.py`） |
| `test/nwb.test.mjs` | phy 会话包导出（exportPhy）+ 打标存储（labelStore）+ zip 容器（zipStore） |
| `test/edf.test.mjs` | EDF/BDF 头解析 / 采样 / EDF+ 注释 / EdfSession / 标注事件栈（eventStore） |
| `test/edfCrossEdfcore.test.mjs` | 自写解析 vs `edfcore` 逐样本三角对拍 |
| `test/onnx.test.mjs` | ONNX proto 自解码 + 图转换（落盘对拍产物配 `run_onnx_cross_checks.py`） |
| `test/appShell.test.mjs` | 文件路由（fileRouter）+ 品牌守卫 + i18n 双语对齐 |

非测试辅助：`test/helpers.mjs`（h5wasm 后端单例、文档深度相等断言、原子写产物）、`test/edf_dump.mjs`（把自写 JS 的 EDF 读数导出成 `test/output/edf_dump.json` 供 python 批读）。

Python 环境用于官方库对数：nir 库（JS 的编辑/写出结果逐位比对）、pyedflib（EDF/EDF+/BDF 解析层读数比对，拒读的坑样本记 skipped 清单）与 onnx 库（ONNX 导入对拍）。**Python 环境用 uv 管理**：`pyproject.toml` 声明依赖（nir 1.0.8 + numpy + h5py + pyedflib + onnx），`uv.lock` 锁定精确版本。

```bash
uv sync          # 一键生成 .venv 并按 uv.lock 安装（首次或依赖变更后）
npm test         # 全套：node --test + 6 个 python 官方库对数批
```

- nir 版本追踪：当前钉 `nir==1.0.8`，即 PyPI 最新版（2026-11-29 核对）。升级时改 `pyproject.toml` 的版本号 → `uv sync` → 重跑全部对数测试，任何差异都视为官方行为变更，须先定位再适配。
- 单项命令：

| 命令 | 内容 |
|---|---|
| `npm run test:node` | 只跑 node --test（8 个文件全跑） |
| `npm run test:edit` | `nirEdit.test.mjs` + `run_e2e_check.py` |
| `npm run test:subgraph` | `nirEdit.test.mjs` + `run_subgraph_checks.py` |
| `npm run test:prune-group` | `nirTransform.test.mjs` + `run_prune_group_checks.py` |
| `npm run test:edf` | `edf.test.mjs` + `edfCrossEdfcore.test.mjs` + `run_edf_cross_checks.py` |
| `npm run test:cross` | 只跑 `run_cross_checks.py`；它读 roundtrip 落盘产物，需先跑过 `test:node` 或 `npm test` |

- NIR 校验规则摘要：带环图官方接受（纯环在校验层拦）；`nir.read` 默认类型检查会跑 `infer_types`；神经元内部参数必须同形；多端口子图官方读不回，校验层标 error 挡在导出闸门。导出必须过全部校验后**原样写出**，保证无损约定。
- 测试资产：
  - NIR 锚点模型：`test/complex_nir_test_model.nir` **不入库**——`npm test` 链首由 `test/create_complex_nir.py` 现场生成（np.random.seed(20261129) + 钉住的 nir 1.0.8 API；只写一个文件保证字节逐位可复现，脚本尾自校验 sha256 冻结值 `de798780…343173e`，失配即非零退出挡住整条测试链）。读/编辑/子图/剪枝成组各域与 3 个 python 对批共用该文件，文件内 version 判据为 `1.0.8`（官方写出自动盖章）；升级 nir/h5py/numpy 任一依赖都须重跑生成器核对冻结哈希。旧 1.0.6 二进制锚点已于 2026-11-29 删除（无种子权重逐位复现已证实不可行，用户裁决换新锚点；输入/输出 shape 保留 int32，与既有 dtype 判据一致）。
  - 其他 NIR 模型：`test/all_types_model.nir`（官方库生成的 19 类全覆盖模型）、`test/legacy_no_vreset.nir`（旧式缺省字段样本，仍由旧文件承担旧格式兼容测试）、`test/shape_expectations.json`（官方 `infer_types` 期望）。
  - `test/fixtures/edf/`：4 件官方校准文件（calib.rec / edffile.rec / K-complex.rec / PositiveSpikes.edf，来源 edfplus.info 的 Bob Kemp 校准文件集，可自由分发但不得改动内容）+ 7 个合成坑样本。合成样本由 `data/scripts/` 下的生成器产出（`gen_edf_samples.py`；该目录是 gitignore 的本地目录，生成物入库，测试不依赖生成器在场）。
  - `test/fixtures/onnx/`：7 个 KB 级受控模型（`data/scripts/gen_onnx_samples.py` 生成），ONNX 导入对拍用。
  - Osas 官方语料（`data/corpus/edf/`）不入库，在场才进对拍（不在场相关用例自动跳过）。
- ONNX 导入对数批：`test/run_onnx_cross_checks.py`（onnx 库独立解码 7 个 fixture 与 JS 解析器比 checksum/形状/算子序列 + 官方 nir 库读回 JS 转换产物 + 2 个阴性对照；注：本环境 onnx wheel 未注册 op schema，checker/shape_inference 不可用，形状判据为脚本内声明值）。

## 发布流程

1. 版本号三处同步：`package.json`、`src/i18n/locales/zh.js`、`src/i18n/locales/en.js`；
2. `npm test` + `npm run build` 全过；
3. 部署 GitHub Pages：构建产物推 `gh-pages` 分支（vite `base` 固定为 `/spikevis/`，改动会导致线上白屏）；
4. 线上验证：轮询 bundle 文件名确认新版本已生效。
