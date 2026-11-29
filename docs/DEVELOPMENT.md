# 开发规范（DEVELOPMENT）

本文件是入库的**开发规范**：架构约定、校验与导出规则、测试、发布流程。

两点边界说明：面向使用者的操作说明在应用内"帮助"弹窗（`HelpDialog.vue` + i18n），不落仓库文件；内部资料（调研、判据采数等）存放于 `private/`（不入库），不出现在本文件与仓库内容中。

## 产品与品牌约定

- 产品名 **Spike Vis**（仓库/包名 spikevis）。NIR、NWB 只作为"格式/模式"词使用，不得再进入产品名。
- **视图路由约定**：打开/拖拽文件按扩展名自动选择视图（.nwb→数据打标；.nir/.json→编辑器；.h5/.hdf5 内容嗅探 `/units` 或 `/general`），路由判定必须是可单测的纯函数（`src/io/fileRouter.js`）。
- 用户可见文案一律走 i18n 双语（`src/i18n/locales/{zh,en}.js`），`test/i18nParity.test.mjs` 保证两语言 key 对齐；用户可见处不得出现内部术语与内部编号。
- 许可义务：`src/nwb/licenses.js` 里的 h5wasm（NIST 声明）与 HDF5 版权文本必须随"关于"页保留，不得移除（h5wasm 许可条款要求保留声明并注明来源）。

## 架构总览

| 模块 | 职责 | 依赖边界 |
|---|---|---|
| `src/core/nir/` | NIR 核心纯函数：读/写（无损）、形状推断（对照官方 nir 1.0.8 移植）、编辑、通道剪枝、成组/解组、校验、历史栈 | 零 Vue、零 h5wasm（h5wasm 走适配器 `backend-h5wasm.js`） |
| `src/nwb/` | NWB 读取层：worker + 本地文件整读、DynamicTable 逐列解析、labelStore 快照栈、zipStore/exportPhy（phy 兼容会话包） | 零 Vue，可整体搬迁 |
| `src/io/` | 胶水层：nirIO、editorActions、fileRouter（视图路由纯函数） | — |
| `src/components/` | Vue 界面：画布、侧栏、菜单、DataView/UnitList/RasterView/LabelPanel、HelpDialog | — |

NIR 校验/剪枝/成组的官方库实测依据写在 `src/core/nir/` 对应文件头注释与对数测试注释里，不在本文件展开。

## 格式扩展规则

按"格式分层"决定支持策略：

- 交付层（NWB / 只读分享）：已支持，继续打磨；
- 分拣层（phy / Kilosort / SpikeInterface 会话导入）：下一优先，是现有导出的镜像功能，覆盖全部 Kilosort 用户；
- 采集层（Plexon / Blackrock / Intan 等厂商私有格式）：不自研读取器；是否纳入按用户反馈与需求频率决定，优先倾向接 NeuroConv 转 NWB 的引导。

## 测试（Python 侧用 uv 管理）

JavaScript 测试用 `node --test`（199 项：NIR 读/往返/推断/编辑/剪枝/成组/子图对数 + NWB 打标导出 + 品牌/i18n 守卫）。Python 环境仅用于官方 nir 库对数（JS 的编辑/写出结果与官方实现逐位比对）。**Python 环境用 uv 管理**：`pyproject.toml` 声明依赖（nir 1.0.8 + numpy + h5py），`uv.lock` 锁定精确版本。

```bash
uv sync          # 一键生成 .venv 并按 uv.lock 安装（首次或依赖变更后）
npm test         # 全套：node --test 199 项 + 4 个 python 官方库对数批
```

- nir 版本追踪：当前钉 `nir==1.0.8`，即 PyPI 最新版（2026-11-29 核对）。升级时改 `pyproject.toml` 的版本号 → `uv sync` → 重跑全部对数测试，任何差异都视为官方行为变更，须先定位再适配。
- 单项命令：`npm run test:edit` / `test:cross` / `test:prune-group` / `test:subgraph`。
- NIR 校验规则摘要：带环图官方接受（纯环在校验层拦）；`nir.read` 默认类型检查会跑 `infer_types`；神经元内部参数必须同形；多端口子图官方读不回，校验层标 error 挡在导出闸门。导出必须过全部校验后**原样写出**，保证无损约定。
- 测试资产：`test/*.nir`（含官方库生成的 all_types 覆盖模型）、`test/shape_expectations.json`（官方 `infer_types` 期望）。生成器在 `data/scripts/`（本地目录，不入库；生成物已入库，测试不依赖生成器）。

## 发布流程

1. 版本号三处同步：`package.json`、`src/i18n/locales/zh.js`、`src/i18n/locales/en.js`；
2. `npm test` + `npm run build` 全过；
3. 部署 GitHub Pages：构建产物推 `gh-pages` 分支（vite `base` 固定为 `/spikevis/`，改动会导致线上白屏）；
4. 线上验证：轮询 bundle 文件名确认新版本已生效。
