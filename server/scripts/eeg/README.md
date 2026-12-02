# EEG 解码示例（桥 3）：EEGMMIDB / OpenBMI → 速率转换 IF 与 SpikingJelly 脉冲网络

把 EEG 运动想象解码接到脉冲网络主线的完整闭环，覆盖三条可复现路线与跨后端对照：
1. **经典基线**：CSP+LDA 与 FBCSP（4 频带 CSP 对数方差 + LDA）；
2. **ANN → SNN 速率转换（`reluMode: 'if-rate'`）**：训练 EEGNet-ReLU，估计逐层激活尺度 $\lambda$，经本仓库 ONNX→NIR 导入器转成无泄漏 `IF` 脉冲网络并做 $T$ 步发放率读出；
3. **直接训练脉冲网络（SpikingJelly）**：用代理梯度 BPTT 直接训练 1D 卷积 IF/LIF 脉冲网络，调用官方 `spikingjelly.activation_based.nir_exchange.export_to_nir(..., dt=1e-3)` 导出标准 `.nir`。

## 数据集与许可

### 1. PhysioNet EEGMMIDB 1.0.0
- **来源**：<https://physionet.org/content/eegmmidb/1.0.0/>（按被试目录 `S001/S001R01.edf .. R14.edf` 分发）。
- **许可**：ODC-BY 1.0（Open Data Commons Attribution License）。数据在 `data/eegmmidb/`（不入库）。
- **引用**：
  - Schalk, G., McFarland, D.J., Hinterberger, T., Wolpaw, J.R., "BCI2000: A General-Purpose Brain-Computer Interface (BCI) System", IEEE Trans. Biomed. Eng. 51(6):1034-1043, 2004.
  - Goldberger, A.L. et al., "PhysioBank, PhysioToolkit, and PhysioNet", Circulation 101(23):e215-e220, 2000.
- **规模与预处理**：109 人 × 64 通道 × 160 Hz；取任务 2 运动想象 run（R04/R08/R12），带通 4–40 Hz + 60 Hz 陷波 + 平均参考，事件后 0–3 s（480 点），段内逐通道 z-score，左右手两类（T1=0 / T2=1）。实测 S088/S092/S100 三个被试的原始 EDF 为 128 Hz，预处理时统一重采样到 160 Hz（`preprocess.py` 内置，其余 106 人不受影响）。

### 2. THOR × NeuroBench 2026（OpenBMI / Lee2019_MI）
- **来源**：<https://huggingface.co/datasets/NeuroBench/thor_eeg_mi>（由 `fetch_openbmi.py` 下载并按 HuggingFace LFS SHA-256 逐文件校验）。
- **原始论文与许可**：Lee, Min-Ho et al., "EEG dataset and OpenBMI toolbox for three BCI paradigms: an investigation into BCI illiteracy", GigaScience 8(5):giz002, 2019（GigaDB 原始数据 CC0 1.0；HuggingFace 镜像仓库未附独立许可文件）。数据在 `data/openbmi/`（不入库）。
- **规模**：54 人 × 62 通道 × 100 Hz，已带通 8–30 Hz，窗口 1.0–3.5 s（250 点），左右手两类；公开集仅含 `train`（7,344 段，左右各 3,672）与 `val`（1,728 段，左右各 864），比赛私有 `test` 集未公开。

## 结果汇总

### A. EEGMMIDB 快速档留出划分（S001–S012 训练 540 段 / S013–S016 留出 180 段）

| 路线 | 种子 | 训练侧 / 模拟 | JS 引擎 | reference | norse | spikingjelly | snntorch | sinabs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FBCSP（4 频带 CSP+LDA） | 确定性 | **0.628** | — | — | — | — | — | — |
| CSP+LDA（宽带） | 确定性 | 0.533 | — | — | — | — | — | — |
| EEGNet-2D-ReLU → `Threshold`（默认） | 1 (seed 0) | 0.578 | 0.550（几乎全判一类） | 拒读（注 1） | 拒读（注 1） | 拒读（注 1） | 拒读（注 1） | 拒读（注 1） |
| EEGNet-2D-ReLU → `if-rate`（T=16 / T=32） | 1 (seed 0) | 0.578 | **0.600 / 0.606** | 拒读（注 1） | 拒读（注 1） | 拒读（注 1） | 拒读（注 1） | 拒读（注 1） |
| EEGNet-1D-ReLU → `if-rate`（T=32, dt=1.0） | 6 均值 / seed 0 | 0.624±0.038 / **0.583** | **0.567** | **0.567** | **0.567** | **0.567** | **0.567** | **0.567** |
| SpikingJelly 直训 IF（T=16, dt=1e-3） | 6 均值 / seed 0 | 0.645±0.016 / **0.667** | **0.667** | **0.667** | **0.667** | **0.667** | **0.667** | **0.667** |
| SpikingJelly 直训 LIF（τ=4, T=16, dt=1e-3） | 6 均值 / seed 0 | 0.622±0.047 / **0.561** | **0.561** | **0.561** | **0.561** | **0.561** | **0.561** | **0.561** |

**跨后端对齐说明（实测定位）**：
- **注 1（非方形 Conv2d）**：`server/spikevis_server/protocol.py` 调用 `nir.dict2NIRNode(type_check=True)`，触发官方 `nir 1.0.8` 的 `Conv2d.__post_init__` 缺陷（把 `weight.shape[2]` 同时当成高和宽做形状推断），因此 `eegnet_relu_ifrate.nir`（核 `(1,63)` / `(64,1)` / `(1,8)`）被 HTTP 服务端 `400 bad-nir` 拒绝；本仓库 JS 参考引擎按真实二维核计算，无此问题。改用纯 `Conv1d` 的 1D-EEGNet 即可避开该官方缺陷，通过全部 5 个本机后端的 `type_check=True`。
- **语义对齐后全后端一致**：服务端所有后端已完成 NIR 语义对齐（请求 `dt` 生效、`tau` 秒→步数换算、`r`/`v_leak`/`v_reset` 生效、每步最多 1 个脉冲、严格大于阈值、硬复位）。上述 3 个 1D-EEGNet NIR 模型（if-rate IF、直训 IF、直训 LIF）在 `reference` / `norse` / `spikingjelly` / `snntorch` / `sinabs` 五个后端上的 180 段留出准确率全部一致（`0.567`、`0.667`、`0.561`），其中直训 IF 的 `sn1` 脉冲总数五个后端逐位一致（`4,458,502`，每样本每步平均 `1548.09`）。

### B. EEGMMIDB 跨被试 k 折交叉验证（6 种子）

采用按被试均匀切分的 k 折交叉验证（同一被试绝不跨训练/测试，内置交集守卫）：

| 子集与折数 | FBCSP（折均值±折 std） | EEGNet-1D-ReLU（6 种子均值±种子 std） | SpikingJelly 直训 IF（T=16，6 种子均值±种子 std） | 折 0 seed 0 JS NIR 对账 |
| --- | --- | --- | --- | --- |
| S001–S016（16 人, 720 段, 4 折） | 0.608 ± 0.043 | **0.641 ± 0.025** | **0.648 ± 0.022** | if-rate `0.628==0.628`；SJ `0.633==0.633` |
| S001–S050（50 人, 2,250 段, 5 折） | 0.617 ± 0.031 | **0.753 ± 0.007**（折 std 0.035） | **0.756 ± 0.008**（折 std 0.039） | if-rate `0.687→0.691`；SJ `0.736==0.736` |
| S001–S109（109 人, 4,918 段, 5 折） | 0.639 ± 0.023 | **0.810 ± 0.003**（折 std 0.024） | **0.788 ± 0.008**（折 std 0.027） | if-rate `0.806→0.790`；SJ `0.792==0.792` |

全量 109 人判据核对（跑前写死：每条路线全量均值 ≥ 50 人均值 − 0.03）：FBCSP `0.639 ≥ 0.587`、EEGNet-1D `0.810 ≥ 0.723`、SpikingJelly IF `0.788 ≥ 0.726`，三条全部通过且实际均高于 50 人（数据更多带来的一致提升）。EEGNet if-rate 的 JS 对账 Δ = −0.016（速率转换是近似读出，非逐位一致，属预期）；SpikingJelly 导出对账逐位一致（`0.792==0.792`）。

### C. OpenBMI / THOR × NeuroBench 2026 公开验证集（54 人, 7,344 训练 / 1,728 验证）

| 路线 | 种子 | 验证集准确率（1,728 段） | JS 引擎 NIR（seed 0, 全量 1,728 段） | 备注 / SynOps |
| --- | --- | --- | --- | --- |
| FBCSP（8–12/12–16/16–22/22–30 Hz） | 确定性 | 0.685 | — | 100 Hz，62 通道 |
| EEGNet-1D-ReLU → `if-rate`（T=32） | 6 均值 / seed 0 | **0.699 ± 0.006** / **0.707** | **0.706**（Δ = −0.0006） | 权重/偏置按训练集 99.9 分位归一化 |
| SpikingJelly 直训 IF（T=16, dt=1e-3） | 6 均值 / seed 0 | 0.671 ± 0.006 / **0.677** | **0.677**（Δ = 0.0000） | 自算 SynOps：全步 19.64M / 首层缓存 2.90M（发放率 0.218 / 0.149） |

**与 THOR × NeuroBench 2026 Track 1 冠军（73.38%）的可比性说明**：
1. **划分不同**：冠军 73.38% 是在比赛**私有 test 集**上评测的；HuggingFace `NeuroBench/thor_eeg_mi` 仅公开 `train`（7,344）与 `val`（1,728），上表全部在公开 `val` 集评测。
2. **通道数一致于官方例程、不同于赛题简介 prose**：赛题页面文字提到 20 电极运动皮层子集，但 HuggingFace 实际分发的 `NeuroBench/thor_eeg_mi` 与 GitHub `NeuroBench/neurobench/examples/eeg_mi` 均使用全部 **62 通道**（100 Hz、8–30 Hz、250 点），本表按官方数据与例程使用全部 62 通道。
3. **SynOps 口径**：本机 `server/.venv` 未安装 `neurobench` 包，SynOps 按赛题公开公式 `SynOps = MACs + 0.1 * ACs` 自算并同时列出全步与首层静态缓存两项，不与官方 harness 榜单直接排位。

## 复现命令（仓库根目录，用 `server/.venv`）

```bash
# 1. EEGMMIDB 预处理（子集或全量 109 人）
server/.venv/bin/python server/scripts/eeg/preprocess.py --subjects S001:S050 --out data/eegmmidb/cache/mi2_S001_S050.npz
# 全量 109 人下载完成后（检查 data/eegmmidb/logs/fetch_full.log）：
server/.venv/bin/python server/scripts/eeg/preprocess.py --subjects S001:S109 --out data/eegmmidb/cache/mi2_S001_S109.npz

# 2. ONNX -> if-rate NIR（估计尺度 + 转换 + 落旁文件）
server/.venv/bin/python server/scripts/eeg/nir_rate_eval.py \
  --estimate-scales \
  --onnx data/eegmmidb/models/eegnet_relu_eegmmidb.onnx \
  --npz data/eegmmidb/cache/mi2_S001_S002_S003_S004_S005_S006_S007_S008_S009_S010_S011_S012_S013_S014_S015_S016.npz \
  --split-json data/eegmmidb/models/train_result.json \
  --out data/eegmmidb/models/eegnet_relu_scales.json
node server/scripts/eeg/onnx_to_nir.mjs \
  data/eegmmidb/models/eegnet_relu_eegmmidb.onnx \
  public/samples/eegnet_relu_ifrate.nir \
  --relu-mode if-rate --scales data/eegmmidb/models/eegnet_relu_scales.json \
  --steps 32 --dt 1.0 --out-scales public/samples/eegnet_relu_ifrate.scales.json

# 3. 1D-EEGNet（Conv1d，过官方 type_check=True）+ SpikingJelly 直训 + 跨后端评估
server/.venv/bin/python server/scripts/eeg/train_eegnet1d.py \
  --npz data/eegmmidb/cache/mi2_S001_S002_S003_S004_S005_S006_S007_S008_S009_S010_S011_S012_S013_S014_S015_S016.npz \
  --split-json data/eegmmidb/models/train_result.json
server/.venv/bin/python server/scripts/eeg/train_spikingjelly.py \
  --npz data/eegmmidb/cache/mi2_S001_S002_S003_S004_S005_S006_S007_S008_S009_S010_S011_S012_S013_S014_S015_S016.npz \
  --split-json data/eegmmidb/models/train_result.json --neuron if --T 16 --dt 1e-3 --tag eegnet1d_sj_if
# 先另起本机服务（--port 8809 --token <TOKEN>），再调：
server/.venv/bin/python server/scripts/eeg/nir_rate_eval.py \
  --nir data/eegmmidb/models/eegnet1d_relu_ifrate.nir \
  --npz data/eegmmidb/cache/mi2_S001_S002_S003_S004_S005_S006_S007_S008_S009_S010_S011_S012_S013_S014_S015_S016.npz \
  --split-json data/eegmmidb/models/train_result.json \
  --steps 32 --dt 1.0 --backends js,reference,norse,snntorch,sinabs,spikingjelly \
  --server-url http://127.0.0.1:8809 --token <TOKEN>

# 4. 全量 EEGMMIDB 5 折 6 种子评估（支持 --subjects 子集）
server/.venv/bin/python server/scripts/eeg/eval_eegmmidb_full.py \
  --npz data/eegmmidb/cache/mi2_S001_S109.npz --folds 5 --seeds 0,1,2,3,4,5 --eval-nir-fold0 \
  --out data/eegmmidb/models/eval_eegmmidb_s109_5fold.json

# 5. OpenBMI（THOR x NeuroBench 2026）下载与三条线评估
server/.venv/bin/python server/scripts/eeg/fetch_openbmi.py
server/.venv/bin/python server/scripts/eeg/eval_openbmi.py --seeds 0,1,2,3,4,5 --js-max-samples 0
```

## 样例与文件清单

- `public/samples/eegnet_relu.onnx`（46 KB）与 `eegnet_relu.nir`（104 KB）：默认 Threshold 转换对照样例
- `public/samples/eegnet_relu_ifrate.nir`（137 KB）与 `eegnet_relu_ifrate.scales.json`（350 B）：`reluMode: 'if-rate'` 速率转换样例（尺度表同时写入 NIR 节点与图 `metadata`）
- `public/samples/eegnet_sj_if.nir`（117 KB）：SpikingJelly 直接训练 IF 脉冲网络官方导出样例（过 `nir.read(..., type_check=True)`）
- 脚本：`fetch_eegmmidb.py`、`preprocess.py`、`dataset.py`、`classic_baselines.py`、`train_eegnet.py`、`train_eegnet1d.py`、`train_spikingjelly.py`、`onnx_to_nir.mjs`、`nir_js_eval.mjs`、`nir_rate_eval.py`、`fetch_openbmi.py`、`eval_openbmi.py`、`eval_eegmmidb_full.py`
- 测试：`test/eegnetOnnx.test.mjs`（16 例，含 8 例 `reluMode: 'if-rate'` 与样例测试）+ `test/run_eegnet_cross_check.py`

## 已知限制

- **全量 109 人 EEGMMIDB（已完成）**：数据下载完毕后已实测 109 人（S001–S109，4,918 段）5 折 × 6 种子完整结果，见上表 B 与 `data/eegmmidb/models/eval_eegmmidb_s109_5fold.json`（总耗时约 59 分钟）。三条路线全量均值均高于 50 人子集，判据（全量 ≥ 50 人 − 0.03）全部通过。50 人子集结果保留作对照（`eval_eegmmidb_s050_5fold.json`）。
- **非方形 Conv2d 与本机服务**：`nir 1.0.8` 的 `Conv2d` 类型推断把 `weight.shape[2]` 误用于两维，带非方形核的 `eegnet_relu_ifrate.nir` 无法通过本机服务的 `type_check=True` 解析入口；1D-EEGNet（`Conv1d`）与 SpikingJelly 导出样例不受此限。
- **前端 UI 接入**：`OnnxImportDialog` 尚未增加 `reluMode: 'if-rate'` 开关（待前端重构后按 `convertOnnxToNir(graph, { reluMode, rateScales, rateSteps, rateDt })` 与 `estimateActivationScales` 接入）。
