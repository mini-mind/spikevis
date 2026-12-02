/**
 * 各框架加载 .nir 的最小代码片段（纯数据，零依赖，不做界面）。
 *
 * 内容依据（2026-11-30 WebFetch 实读各官方示例页，URL 逐项写在片段头注释）：
 * 转换调用一律照抄示例页的官方 API；示例页大多演示"内存里建 NIRGraph 再转换"，
 * 只有 SpiNNaker2/Spyx 页直接演示了 nir.read(文件)，其余片段用官方 nir.read(FILE)
 * 替换那一步（FILE 形参在最上面，改名即可）；示例页没演示到前向的框架，按该框架
 * 的通用调用约定补一行并注明。片段头部注明来源页与该目标读入支持的节点集合
 * （与 src/core/nir/compat.js 的 NIR_TARGETS 同源同步）。
 *
 * 本机实测轮（2026-12-01）：rockpool / spyx 两段改为本机服务同款入口（与
 * server/spikevis_server/backends/ 对应模块的实际调用一致，差异提示取自该模块
 * notes）；新增 spikingjelly（官方 nir_exchange 入口）与 brian2（没有官方 NIR
 * 适配入口，片段改为"用本机服务跑"的说明型片段，不伪造 API）两段。
 *
 * 本机实测第三轮（2026-12-01）：nengo / brainpy 两段为"用本机服务跑"的说明型
 * （两者均无官方 NIR 入口——nengo 是本机服务自研适配、brainpy 是自写映射），
 * 并写明 brainpy / spinnaker2 的独立环境怎么建、为什么要独立环境；jaxsnn /
 * spinnaker2 段改为本机服务同款的官方入口（jaxsnn.event.from_nir +
 * ConversionConfig、spinnaker2.s2_nir.from_nir + ConversionConfig）并附实测
 * 差异提示（取自对应后端模块 notes）。
 */
export const NIR_SNIPPETS = [
  {
    target: 'norse',
    language: 'python',
    title: 'Norse：加载 .nir 并跑一步推理',
    code: `# 来源：https://neuroir.org/docs/examples/norse/nir-conversion/
# 读入支持：Conv2d, Flatten, Affine, CubaLIF, IF, LI, LIF, SumPool2d
import nir
import torch
import norse.torch as norse

FILE = "model.nir"  # 改成你的 .nir 文件名

network = norse.from_nir(nir.read(FILE))
# 一步前向：输入形状 (batch, in_features)，in_features 按图输入维替换；
# SequentialState 约定返回 (输出, 状态)
out, state = network(torch.randn(1, in_features))
`,
  },
  {
    target: 'snntorch',
    language: 'python',
    title: 'snnTorch：加载 .nir 并跑一步推理',
    code: `# 来源：https://neuroir.org/docs/examples/snntorch/nir-conversion/
# 读入支持：Conv2d, Flatten, Affine, Linear, CubaLIF, IF, LIF, AvgPool2d
import nir
import torch
from snntorch.import_nir import import_from_nir

FILE = "model.nir"  # 改成你的 .nir 文件名

net = import_from_nir(nir.read(FILE))
# 一步前向：输入形状 (batch, in_features)
out = net(torch.randn(1, in_features))
`,
  },
  {
    target: 'lava-dl',
    language: 'python',
    title: 'Lava-DL：加载 .nir 并转换（上游已归档）',
    code: `# 来源：https://neuroir.org/docs/examples/lava/nir-conversion/
# 读入支持：Conv2d, Flatten, Affine, Linear, CubaLIF, IF, LIF, SumPool2d
# 注意：上游 lava-nc/lava-dl 已于 2026-05 归档，只可用不再维护；
# 转换经 nir-to-lava 库。示例页演示到转换为止（无前向示例）。
import nir
from nir_to_lava import ImportConfig, LavaLibrary, import_from_nir

FILE = "model.nir"  # 改成你的 .nir 文件名

ng = nir.read(FILE)
import_config = ImportConfig(library_preference=LavaLibrary.LavaDl)
net = import_from_nir(ng, import_config)
`,
  },
  {
    target: 'sinabs',
    language: 'python',
    title: 'Sinabs：加载 .nir 并跑一步推理',
    code: `# 来源：https://neuroir.org/docs/examples/sinabs/nir-conversion/
# 读入支持：Conv1d, Conv2d, Flatten, Affine, IF, LI, LIF, SumPool2d
import nir
import torch
from sinabs import from_nir

FILE = "model.nir"  # 改成你的 .nir 文件名

model = from_nir(nir.read(FILE), batch_size=1)
# 一步前向：sinabs 输入形状 (batch, time, features)
out = model(torch.zeros(1, timesteps, in_features))
`,
  },
  {
    target: 'rockpool',
    language: 'python',
    title: 'Rockpool：加载 .nir 并跑一步推理（本机实测入口）',
    code: `# 本机实测入口（spikevis-server 同款调用）：rockpool 3.1.0（torch 底座）
# 实测读入支持：Affine, Linear, LIF, CubaLIF
# 注意：官方映射未实现 Conv1d/Conv2d/池化/Flatten/Scale/Threshold/Delay/I/IF/CubaLI；
# LI 实测不可用——官方转换把 tau 截成整数（tau.int()，0.02->0），输出恒 0。
# 数值差异：单步方程 v <- v*exp(-dt/tau) + x + v_leak（输入项不乘 (1-exp(-dt/tau))），
# 发放判定 >=（非严格大于）、减法复位、一步可发多个脉冲。
# 另：rockpool 3.1.0 按老版 NIR 字段名读 LIF 的 tau_mem；若你的 nir 版本里该量叫
# tau，需先在副本上把 tau 镜像成 tau_mem 再传入（spikevis-server 在深拷贝上做这一步）。
import nir
import torch
from rockpool.nn.modules.torch.nir import from_nir

FILE = "model.nir"  # 改成你的 .nir 文件名

model = from_nir(nir.read(FILE))
# 一步前向：rockpool 模块可直接以 (batch, features) 或 (batch, time, features) 调用
out = model(torch.zeros(1, in_features))
`,
  },
  {
    target: 'nengo',
    language: 'python',
    title: 'Nengo：用本机服务运行 .nir（自研适配，无官方 NIR 入口）',
    code: `# Nengo 库内没有官方 NIR 适配入口（官网示例页只是手写映射代码，仅覆盖 Affine/LI/LIF），
# 不存在通用的加载函数；本工具通过本机服务的自研适配在 Nengo 上运行 .nir：神经元按
# NIR 方程写成 nengo NeuronType 子类，用 Nengo 内置 LIF 同款的精确指数解离散化
# （含子步发放时刻记账），无状态节点走 numpy 前向；与参考引擎数学同解，实测差异只剩
# float32/float64 的舍入（~4e-7），是本机跨后端对比中离参照最近的后端。
# 用法（在本仓库；nengo 在主环境后端组里）：
#   cd server && uv sync
#   uv run spikevis-server
# 然后打开网页"仿真"面板连接本机服务，勾选 nengo 后端即可运行与对比。
# 读入支持（本机实测）：Affine, Linear, Scale, Flatten, Delay, Threshold, I, IF,
# LI, LIF, CubaLI, CubaLIF, Conv1d, Conv2d, AvgPool2d, SumPool2d
# 性能提示：每个波次构建一次 nengo.Simulator，适合神经元数千以内、步数百步以内的图；
# 全程 CPU。
`,
  },
  {
    target: 'spinnaker2',
    language: 'python',
    title: 'SpiNNaker2：加载 .nir 并上芯片/仿真器跑（本机实测入口）',
    code: `# 本机实测入口（spikevis-server 同款调用）：spinnaker2 0.8.5。
# 官方入口：spinnaker2.s2_nir.from_nir(graph, ConversionConfig) -> (网络, 输入群, 输出群)；
# 转换本身不做数值仿真——有芯片/s2-sim2 走硬件，没有时用上游自带的 Brian2 回退仿真器。
# 读入支持（官方映射实测）：Affine, Linear, Conv2d, SumPool2d, Flatten, LIF, IF, CubaLIF；
# Conv1d 的边会被官方静默丢弃（勿用）；LI/CubaLI/I/Scale/Threshold/Delay/AvgPool2d 不支持。
# 结构约束：图以"神经元 -> Output"结尾、脉冲源不能直连神经元、不能连续两层权重层。
# 硬件语义：权重定点 floor(|w|)（|w|<1 一律变 0、上限 127）、输入只认脉冲（幅度丢弃）、
# 指数积分、减法复位。
# 安装：上游把 nir 钉在 1.0.4，与主环境冲突，需独立环境；py-spinnaker2 在国内镜像无包，
# 由 uv 按 pyproject 从 GitLab 克隆安装：
#   cd server/envs/spinnaker2 && uv sync
# （本机服务的 spinnaker2 后端就是经这个独立环境子进程运行的。）
import nir
from spinnaker2 import hardware, s2_nir, brian2_sim

FILE = "model.nir"  # 改成你的 .nir 文件名

nir_model = nir.read(FILE)
nir_model.infer_types()

conversion_cfg = s2_nir.ConversionConfig()
conversion_cfg.output_record = ["v", "spikes"]
conversion_cfg.dt = 1
conversion_cfg.scale_weights = True

net, inp, outp = s2_nir.from_nir(nir_model, conversion_cfg)
hw = brian2_sim.Brian2Backend()  # 无芯片时的官方回退；真芯片用 hardware.SpiNNaker2Chip(eth_ip=...)
hw.run(net, timesteps)
`,
  },
  {
    target: 'spyx',
    language: 'python',
    title: 'Spyx：加载 .nir 并跑一步推理（本机实测入口）',
    code: `# 本机实测入口（spikevis-server 同款调用）：spyx 0.1.20（jax/haiku 底座）
# 实测读入支持：LIF, IF, CubaLIF, Flatten；Linear/Affine/Conv2d 仅当后一节点恰为
# CubaLIF 时可用（官方参数换算 bug：否则 UnboundLocalError，官方示例图同样过不了）；
# 只接线性链（每个节点 1 入 1 出，分支/扇入不支持）。
# 数值差异：按欧拉折算离散（beta = 1 - dt/tau），权重乘 dt/tau_syn，忽略 r 与 v_leak。
import nir
import spyx
import jax.numpy as jnp

FILE = "model.nir"  # 改成你的 .nir 文件名

nir_graph = nir.read(FILE)
# from_nir 需要一个样本 batch 推形状（(1, 2, *输入形状)），dt 用于权重换算
SNN, params = spyx.nir.from_nir(nir_graph, sample_batch=jnp.zeros((1, 2, in_features)), dt=1e-3)
`,
  },
  {
    target: 'hxtorch',
    language: 'python',
    title: 'hxtorch（BrainScaleS-2）：加载 .nir 并跑一步推理',
    code: `# 来源：https://neuroir.org/docs/examples/hxtorch/nir-conversion/
# 读入支持：Linear, CubaLI, CubaLIF
import nir
import hxtorch.spiking as hxsnn
from hxtorch.spiking.utils.from_nir import ConversionConfig

FILE = "model.nir"  # 改成你的 .nir 文件名

cfg = ConversionConfig()
network = hxsnn.from_nir(nir.read(FILE), cfg)
# 一步前向：输入按输入节点名给 dict（示例页演示到转换 + 单次调用）
out = network({"input": sample_input})
`,
  },
  {
    target: 'jaxsnn',
    language: 'python',
    title: 'jaxsnn：加载 .nir 并取前向函数（本机实测入口）',
    code: `# 本机实测入口（spikevis-server 同款调用）：jaxsnn 0.3.0（jax 底座，事件驱动）。
# 官方入口：jaxsnn.event.from_nir(graph, ConversionConfig) -> 拓扑，done() 给
# (init_fn, apply_fn)。读入支持（官方映射实测）：Input, Linear, CubaLIF
# （其余类型 NotImplementedError）。
# 复制前必读的官方行为（全部实测）：官方把 NIR 的 tau 乘 1e-3（毫秒数值读成秒）；
# 输入只认脉冲（>0 折一个事件，幅度丢弃，每脉冲电荷=权重，w_in 被忽略）；参数只读
# 每层 [0] 元素（非同质层会静默错结果），CubaLIF 的 tau_mem/tau_syn 只允许 1 或 2；
# 权重朝向与 NIR 规范相反（官方按 (入,出) 索引，非方阵权重需先转置——spikevis-server
# 在深拷贝上做这一步）；膜电位不可观测（事件驱动无状态轨迹）。
import nir
import jax
import jaxsnn.event as je

FILE = "model.nir"  # 改成你的 .nir 文件名

DT = 1e-3      # 输入事件时间戳网格与输出分 bin 的步距
STEPS = 100
T_MAX = STEPS * DT

graph = nir.read(FILE)
# n_steps 是每层事件队列的扫描长度（不是时间步），按图里的 CubaLIF 键逐个给
n_steps = {name: 4096 for name, node in graph.nodes.items() if isinstance(node, nir.CubaLIF)}
topology = je.from_nir(graph, je.ConversionConfig(t_max=T_MAX, n_steps=n_steps))
init_fn, apply_fn = topology.done()
params = init_fn(jax.random.PRNGKey(0))
# apply_fn({输入节点名: Spike 事件}, params) -> {节点名: Spike 事件}
# 注意：jaxsnn 在国内镜像无包、需海外软件源；本机服务经主环境安装的 jaxsnn 运行。
`,
  },
  {
    target: 'spikingjelly',
    language: 'python',
    title: 'SpikingJelly：加载 .nir 并跑一步推理（本机实测入口）',
    code: `# 本机实测入口（spikevis-server 同款调用）：spikingjelly 2.1.0
# 读入支持（官方 nir_exchange 映射）：Affine, Linear, Conv1d, Conv2d, AvgPool2d,
# Flatten, IF, LIF, CubaLIF（LI/CubaLI/I/Scale/Delay/Threshold/SumPool2d 不在映射里）。
# 数值差异：按欧拉折算离散（每步 decay = 1 - dt/tau），与精确指数解有系统差；
# 参数约束（不满足即拒绝）：LIF 要求全库均匀 tau、r==1 或 r==tau/dt、v_leak==v_reset，
# IF 要求 r==1/dt，CubaLIF 要求 r==tau_mem/dt、w_in==tau_syn/dt、v_leak==0。
# 缺可选依赖时按官方提示安装 spikingjelly[nir]（需要 nir + nirtorch）。
import nir
import torch
from spikingjelly.activation_based.nir_exchange import import_from_nir

FILE = "model.nir"  # 改成你的 .nir 文件名

net = import_from_nir(nir.read(FILE), dt=1e-3, device="cpu", dtype=torch.float32, step_mode="s")
# 一步前向：输入形状 (batch, in_features)；返回 (输出, 状态字典)
out, state = net(torch.randn(1, in_features))
`,
  },
  {
    target: 'brian2',
    language: 'python',
    title: 'Brian2：用本机服务运行 .nir（无官方 NIR 入口）',
    code: `# Brian2 没有官方 NIR 适配入口，不存在通用的加载函数；本工具通过本机服务的
# 自写映射在 Brian2 上运行 .nir：神经元交给 Brian2 自己的欧拉积分器（显式固定
# euler），无状态节点按参考引擎同款 numpy 前向路由，回边一步延迟。
# 用法（在本仓库；brian2 在主环境后端组里）：
#   cd server && uv sync
#   uv run spikevis-server
# 然后打开网页"仿真"面板连接本机服务，勾选 brian2 后端即可运行与对比。
# 读入支持（本机实测）：Affine, Linear, Scale, Flatten, Delay, Threshold, I, IF,
# LI, LIF, CubaLI, CubaLIF, Conv1d, Conv2d, AvgPool2d, SumPool2d
# 性能提示：Brian2 每步每波次有固定开销，适合神经元数千以内、步数百步以内的图。
`,
  },
  {
    target: 'brainpy',
    language: 'python',
    title: 'BrainPy：用本机服务运行 .nir（自写映射，无官方 NIR 入口）',
    code: `# BrainPy 没有官方 NIR 适配入口，不存在通用的加载函数；本工具通过本机服务的
# 自写映射在 BrainPy 上运行 .nir：神经元交给 BrainPy 自己的积分器（bp.odeint
# 显式固定 euler，与参考引擎的精确指数解有 O(dt) 框架差，dt 减半差减半），
# 无状态节点走 numpy 前向，回边一步延迟。
# BrainPy 依赖的 jax 版本与主环境互斥（spyx 把主环境 jax 锁在 0.5.3，BrainPy 要
# 更新版），所以要单独建独立环境，由主服务以子进程拉起：
#   cd server && uv sync                      # 主环境（服务与其余后端）
#   cd server/envs/brainpy && uv sync         # BrainPy 独立环境
#   cd server && uv run spikevis-server       # 主服务按需自动拉起 BrainPy 子进程
# 然后打开网页"仿真"面板连接本机服务，勾选 brainpy 后端即可运行与对比。
# 读入支持（本机实测）：Affine, Linear, Scale, Flatten, Delay, Threshold, I, IF,
# LI, LIF, CubaLI, CubaLIF, Conv1d, Conv2d, AvgPool2d, SumPool2d
`,
  },
];
