# Spike Vis

开源的脉冲网络工作台：可视化编辑 NIR 模型，在浏览器里仿真，并通过本机服务把同一份模型放到真实类脑框架（Norse、snnTorch、Sinabs、SpikingJelly、Rockpool、Nengo、Brian2、Spyx、BrainPy、jaxsnn、SpiNNaker2）上运行——所有后端都对齐到同一套语义。MIT 许可。

打开文件时按扩展名自动选择对应视图。

![NIR 编辑器与仿真面板：后端清单、运行控件、跨后端对比](docs/screenshot-hero.jpg)

在线版（可在本页查看、编辑与仿真；多框架对比需要 Docker 镜像）：https://mini-mind.github.io/spikevis/

## 为什么做这个

NIR 只定义网络的结构和参数，不定义运行时行为。各框架有自己的离散方式、单位约定和复位规则，同一份文件在每个后端上都可能表现不同，甚至悄悄算错。Spike Vis把这件事摆到明面上并且可复现：一份模型、一份输入，所有框架并排跑。

## 能力

| 模块 | 做什么 | 状态 |
|---|---|---|
| NIR 编辑器 | 节点面板拖拽建图、权重热图、通道剪枝、子图成组、无损读写、兼容性报告与各框架加载代码片段 | 已支持 |
| 本页仿真 | 参考引擎（精确指数解，Web Worker）、脉冲光栅与膜电位探针、NIRData 导入导出、TSV 下载、导出 NWB | 已支持 |
| 本机仿真服务 | `spikevis-server`：在已安装的框架上运行模型、检查可加载性、把每个后端与参照逐节点对比 | 已支持 |
| ONNX 导入 | 批归一化折叠、ReLU 映射（Threshold / LIF / IF 发放率转换）、可选 MaxPool 替代 | 已支持 |
| EDF / EDF+ / BDF | 多通道 EEG 波形查看（零相位带通与 50/60 Hz 陷波，只影响显示）、事件标注、TSV 导入导出 | 附带工具 |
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

完整的支持总表（哪个后端接受哪类节点、以什么方式接入），由 [server/scripts/dump_backend_matrix.py](server/scripts/dump_backend_matrix.py) 实测生成：

| 后端 | 接入 | 离散 | LIF | LI | IF | I | CubaLIF | CubaLI | Lin | Aff | C1d | C2d | AvgP | SumP | Flat | Scale | Thr | Dly | 限制说明 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Reference | 自写映射 | 精确指数解 | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | 纯 numpy 参照实现，语义与冻结约定一致。 |
| Norse | 官方接入 | 显式欧拉 | Y | – | Y | – | Y | – | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | norse 神经元适配（LIFBoxCell / IAFCell / LIBoxCell），按请求 dt 与 NIR 语义对齐，显式欧拉离散化。 |
| snnTorch | 官方接入 | 显式欧拉 | Y | – | Y | – | Y | – | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | snnTorch 神经元适配（Leaky / Synaptic），按请求 dt 与 NIR 语义对齐，显式欧拉离散化，膜电位以 NIR 原单位上报。 |
| Sinabs | 官方接入 | 精确指数解 | Y | Y | Y | – | – | – | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | sinabs 神经元适配（LIF / IAF / ExpLeak），按请求 dt 换算 tau=tau/dt 与单脉冲硬复位对齐，精确指数解离散化。 |
| SpikingJelly | 官方接入 | 显式欧拉 | Y | – | Y | – | Y | – | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | spikingjelly 神经元适配（LIFNode / IFNode / CUBALIFNode），按请求 dt 与 NIR 语义对齐，显式欧拉（Euler）离散化（每步 decay = 1 - dt/tau）；tau/v_threshold/v_reset 须全库均匀且 tau > dt。 |
| Lava-DL | 占位 | — | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | lava-dl 已归档（上游停止维护），官方无稳定 NIR 导入入口；装了也只是列出。（未安装） |
| Lava | 占位 | — | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | – | lava-nc 0.10.0 无官方 NIR 导入入口（整包无 nir 引用，lava.lib 不存在——那是已归档的 lava-dl 的命名空间），按约定不写映射后端，只列条目说明原因。（未安装） |
| Brian2 | 自写映射 | 显式欧拉 | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Brian2 按自己的数值积分方法（显式固定 euler；2.9 的自动选择对线性方程是 exact）与请求 dt 离散，与参照的精确解不同，差异如实保留；回边一步延迟；无状态节点走 numpy 路由；net.run 每步每波次有固定开销，适合神经元数 ≤ 数千、步数 ≤ 数百的图。 |
| Rockpool | 官方接入 | 精确指数解 | Y | – | – | – | Y | – | Y | Y | – | – | – | – | – | – | – | – | rockpool 神经元适配（LIFNeuronTorch / LIFTorch / LinearTorch），按请求 dt 与 NIR 语义对齐（输入缩放、v_leak、单脉冲严格大于、硬复位到 v_reset），精确指数解离散化。 |
| Nengo | 自写映射 | 精确指数解 | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | 自研 NIR 适配：神经元按 NIR 方程写成 nengo NeuronType 子类，用 Nengo 内置 LIF 同款的精确指数解离散化（含子步发放时刻记账，tau_ref=0），由 nengo.Simulator 按请求 dt 推进；LIF 复位到 v_reset（NIR）而非内置的归一化 0；Cuba 系融合 Lowpass(tau_syn) 同款离散；无状态节点走 numpy 路由；全程 CPU，适合神经元 ≤ 数千、步数 ≤ 数百。 |
| Spyx | 官方接入 | 显式欧拉 | Y | Y | Y | – | Y | – | Y | Y | – | Y | – | Y | Y | – | – | – | spyx 神经元适配（spyx.nn.LIF / IF / LI / CuBaLIF，jax/haiku），按请求 dt 与 NIR 语义对齐（r、v_leak、v_reset、单脉冲严格大于、硬复位），显式欧拉离散化；仅支持单输入线性链。 |
| BrainPy | 独立环境 | 显式欧拉 | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | BrainPy 按自己的积分器离散（bp.odeint 显式固定 euler；2.9 默认即 euler），与参照的精确指数解有 O(dt) 框架差（首步 0.075 vs 0.0732，dt 减半差减半），差异如实保留；输入 x 按步内恒定电流直喂方程；回边一步延迟；无状态节点走 numpy 路由；经独立环境子进程执行，首次启动约 2s。 |
| SpiNNaker2 | 独立环境 | 硬件定点 | Y* | – | Y* | – | Y* | – | Y* | Y* | – | Y* | – | Y* | Y* | – | – | – | SpiNNaker2 芯片语义（定点权重 floor 量化、超 127 截断、输入仅收脉冲按 >0 折算、硬复位到 v_reset、指数积分 alpha=exp(-dt/tau)）；本机无 s2-sim2 C 仿真器，默认用官方 Brian2 回退仿真器（spinnaker2.brian2_sim）执行，allow_brian2_fallback=False 可关。 部分节点 check 异常：CubaLI: APIError: .nir 解析失败: AssertionError: （本环境 nir 1.0.4 不认识的节点类型: ['CubaLI']） |
| jaxsnn | 官方接入 | 事件驱动 | – | – | – | – | Y* | – | Y* | – | – | – | – | – | – | – | – | – | jaxsnn 事件驱动适配（jaxsnn.event.from_nir，事件间精确指数解）：已修正官方 tau 单位换算（按 NIR 秒生效）与权重转置；只支持同质 Input/Linear/CubaLIF （r=1、w_in=1、tau_mem/tau_syn ∈ {1,2}）；输入仅收脉冲、膜电位不可观测。 |

Y = 支持，Y* = 支持但带条件，– = 不支持。hxtorch 未接入（需要厂商的专有工具链）。数据由 server/scripts/dump_backend_matrix.py 对每种节点类型构造最小图、逐后端调 check() 实测生成。

## EEG 解码基准

跨被试划分，6 个随机种子的均值 ± 标准差，由 [server/scripts/eeg/README.md](server/scripts/eeg/README.md) 中的脚本产出：

| 路线 | EEGMMIDB，109 人（4,918 段） | OpenBMI 公开验证集（1,728 段） |
|---|---|---|
| 经典 FBCSP | 0.639 ± 0.023 | 0.685 |
| EEGNet 转换为 IF 神经元（发放率） | 0.810 ± 0.003 | 0.706 |
| SpikingJelly 直接训练的脉冲网络 | 0.788 ± 0.008 | 0.677 |

把导出的 NIR 网络放到本工具的参考引擎里运行：SpikingJelly 网络与训练侧完全一致（0.792 = 0.792），EEGNet 转 IF 是近似转换（0.806 → 0.790）。OpenBMI 的数字是公开验证集上的，与在私有测试集上算的比赛成绩不可直接比较。

## 快速上手

网页、仿真服务和全部可运行的后端打在同一个 Docker 镜像里：

```bash
git clone https://github.com/mini-mind/spikevis && cd spikevis
docker build -t spikevis .
docker run --rm -p 8765:8765 spikevis
```

浏览器打开 `http://127.0.0.1:8765/spikevis/` 即可，没有令牌，不用配置；网页自动连上同一容器里的服务：载入 `.nir`，点“在所选后端运行”，选后端。对比表列出每个后端相对本页参照的逐节点偏差。

想从源码运行：`pnpm build`，然后 `cd server && uv sync && uv run spikevis-server --static ../dist`。

## 附带工具

- **EEG 标注（EDF / EDF+ / BDF / REC）**：懒加载的多通道波形浏览，键盘打事件标记（`1`/`2`/`3`/`0`），导出 MNE / EEGLAB / BIDS 可读的 `onset_s / duration_s / label` TSV，也能把 TSV 导入回来（含 BIDS `events.tsv`），与已有标注合并或替换。查看时可开零相位带通与工频陷波，只影响显示，不动原始数据和导出的标注。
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

[English](README.en.md)
