# Spike Vis

开源的脉冲网络工作台：可视化编辑 NIR 模型，在浏览器里仿真，并通过本机服务把同一份模型放到真实类脑框架（Norse、snnTorch、Sinabs、SpikingJelly、Rockpool、Nengo、Brian2、Spyx、BrainPy、jaxsnn、SpiNNaker2）上运行——所有后端都对齐到同一套语义。MIT 许可。

打开文件时按扩展名自动选择对应视图。

![NIR 编辑器与仿真面板：后端清单、运行控件、跨后端对比](docs/screenshot-hero.jpg)

在线版：https://mini-mind.github.io/spikevis/

## 为什么做这个

NIR 只定义网络的结构和参数，不定义运行时行为。各框架有自己的离散方式、单位约定和复位规则，同一份文件在每个后端上都可能表现不同，甚至悄悄算错。Spike Vis把这件事摆到明面上并且可复现：一份模型、一份输入，所有框架并排跑。

## 能力

| 模块 | 做什么 | 状态 |
|---|---|---|
| NIR 编辑器 | 节点面板拖拽建图、权重热图、通道剪枝、子图成组、无损读写、兼容性报告与各框架加载代码片段 | 已支持 |
| 本页仿真 | 参考引擎（精确指数解，Web Worker）、脉冲光栅与膜电位探针、NIRData 导入导出、TSV 下载、导出 NWB | 已支持 |
| 本机仿真服务 | `spikevis-server`：在已安装的框架上运行模型、检查可加载性、把每个后端与参照逐节点对比 | 已支持 |
| ONNX 导入 | 批归一化折叠、ReLU 映射（Threshold / LIF / IF 发放率转换）、可选 MaxPool 替代 | 已支持 |
| EDF / EDF+ / BDF | 多通道 EEG 波形查看与事件标注，导出 TSV | 附带工具 |
| NWB | 脉冲光栅查看、单元打标、导出 phy 兼容会话包，真实放电可直接当仿真刺激 | 附带工具 |

## 所有后端说同一套语义

服务在运行前把每个框架对齐到同一个定义：按请求的步长运行，时间常数从秒换算成步，输入电阻、泄漏电位、复位电位都生效，每步最多一个脉冲，阈值严格大于，膜电位按 NIR 原单位上报。神经元始终由框架自己的神经元类计算；框架表达不了的节点如实报“不支持”，不会带着错的数字跑下去。剩下的差异只有一样，而且确实是框架自己的：方程怎么离散。

同一个 LIF 神经元（时间常数 20 ms，恒定电流 1.5，阈值 1，步长 1 ms）：

| 离散方式 | 后端 | 首步膜电位 | 首次发放 |
|---|---|---|---|
| 精确指数解 | 参考引擎、Sinabs、Rockpool、Nengo | 0.0732 | 第 22 步 |
| 显式欧拉 | Norse、snnTorch、SpikingJelly、Brian2、Spyx、BrainPy | 0.0750 | 第 22 步 |

同一个脉冲解码网络（SpikingJelly 训练，导出 NIR，EEGMMIDB 留出 180 段），在所有支持其节点类型的后端上：

| 后端 | 准确率 | 第一脉冲层脉冲数 |
|---|---|---|
| 参考引擎、Norse、snnTorch、Sinabs、SpikingJelly | 0.667 | 4,458,502，五者完全相同 |

把步长减半到 0.5 ms，所有后端的首步膜电位减半、首次发放时间翻倍；任何后端丢掉输入电阻项，对齐测试都会失败。

未接入：Lava 与 Lava-DL（无官方 NIR 入口，上游已归档）、hxtorch（需要专有工具链）。jaxsnn 与 SpiNNaker2 只接受受限的图结构（同质层 / 二值输入），兼容性检查会按模型如实报告。

## EEG 解码基准

跨被试划分，6 个随机种子的均值 ± 标准差，由 [server/scripts/eeg/README.md](server/scripts/eeg/README.md) 中的脚本产出：

| 路线 | EEGMMIDB，109 人（4,918 段） | OpenBMI 公开验证集（1,728 段） |
|---|---|---|
| 经典 FBCSP | 0.639 ± 0.023 | 0.685 |
| EEGNet 转换为 IF 神经元（发放率） | 0.810 ± 0.003 | 0.706 |
| SpikingJelly 直接训练的脉冲网络 | 0.788 ± 0.008 | 0.677 |

把导出的 NIR 网络放到本工具的参考引擎里运行：SpikingJelly 网络与训练侧完全一致（0.792 = 0.792），EEGNet 转 IF 是近似转换（0.806 → 0.790）。OpenBMI 的数字是公开验证集上的，与在私有测试集上算的比赛成绩不可直接比较。

## 快速上手

编辑、ONNX 导入和参考仿真在浏览器里直接可用，不需要安装。要跑真实框架：

1. 安装服务（需要 [uv](https://docs.astral.sh/uv/)）：
   ```bash
   cd server && uv sync                      # 主环境：服务与多数后端
   cd server/envs/brainpy && uv sync         # BrainPy（它的 jax 版本与主环境互斥）
   cd server/envs/spinnaker2 && uv sync      # SpiNNaker2（上游钉了旧版 nir）
   ```
2. 构建网页并让服务一并托管（同源，令牌自动带入）：
   ```bash
   pnpm build                                 # 仓库根目录，产出 dist/
   cd server && uv run spikevis-server --static ../dist
   ```
   终端会打印带令牌的地址，形如 `http://127.0.0.1:8765/spikevis/#token=…`。
3. 打开该地址，载入 `.nir`，点“仿真”，选后端并运行。对比表列出每个后端相对本页参照的逐节点偏差。

不带 `--static` 时，运行 `uv run spikevis-server`，把令牌粘贴到在线版的仿真面板里。

## 附带工具

- **EEG 标注（EDF / EDF+ / BDF / REC）**：懒加载的多通道波形浏览，键盘打事件标记（`1`/`2`/`3`/`0`），导出 MNE / EEGLAB / BIDS 可读的 `onset_s / duration_s / label` TSV。
- **单元审阅（NWB）**：同步的单元列表与脉冲光栅，键盘打标（`good` / `mua` / `noise`），导出 phy 兼容会话包。真实放电分箱后可以直接作为仿真面板的刺激。

## 开发

需要 Node 22 与 pnpm。

```bash
pnpm install
pnpm dev        # http://localhost:5173
pnpm test       # node --test + 与官方 nir / onnx / pyedflib 库的 Python 对拍
cd server && uv run pytest
pnpm build
```

面向使用者的说明在应用内“文档”弹窗。内部开发文档不随仓库发布。

## 许可

MIT，见 [LICENSE](LICENSE)。

[English](README.md)
