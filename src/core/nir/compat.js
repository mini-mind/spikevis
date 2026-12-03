/**
 * NIR 目标兼容性静态数据与检查（核心层纯函数，零依赖，node 与浏览器通用）。
 *
 * 数据来源（2026-11-30 用 WebFetch 实读，非凭记忆）：
 * - 总表 https://neuroir.org/docs/support/ 给出各框架 Read from NIR / Write to NIR
 *   的 ✓/✗（hardware 平台写回 NIR 普遍无意义，页面原文："hardware platforms are meant
 *   as a runtime of NIR graphs, so it rarely makes sense to convert the hardware
 *   representation back into NIR"）。
 * - 每个目标的 read/write 节点类型集合取自各框架示例页的 "Supported Primitives"
 *   小节原文（source 字段逐项给出页面 URL）。示例页把 Input/Output/NIRGraph 当图的
 *   骨架不单列，故这里 read 集合只含计算原语；checkTargetSupport 把 Input/Output/
 *   NIRGraph 视为结构件恒支持。
 * - lava-dl：NIR 页面声明"does not support conversion of any nodes to NIR"（write=null）；
 *   上游 lava-nc/lava-dl 于 2026-05-13 归档（github.com/lava-nc/lava-dl 仓库通告，
 *   "Patches to this project are no longer accepted by Intel"），archived=true。
 *
 * 实测校正（2026-11-30，本机服务逐节点真试用各框架官方导入，数据与脚本见
 * server/tests/dump_node_support.py 与 server/tests/output/node_support.md）：
 *   - norse 1.1.0 / snntorch 1.0.0 / sinabs 2.0.3 三个目标的 read 以实测为准（read 字段），
 *     官方文档表保留在 docsRead 供对照；实测与文档的出入逐条写在 measured.diff。
 *   - 带参数条件的支持（如 snntorch 的 CubaLIF 要求 r == tau_mem/1e-4）记在 measured.conditions：
 *     节点类型算"支持"但 checkTargetSupport 会把它列进 conditional，界面须明示条件。
 *
 * 实测第二轮（2026-12-01，同一数据源 node_support.md + 各后端模块 notes）：
 *   - rockpool 3.1.0 / spyx 0.1.20 升级为实测档（read 以实测为准，原文档表留在 docsRead）；
 *   - 新增 spikingjelly 2.1.0 与 brian2 2.9.0 两个目标——NIR 官方支持表没有收录它们，
 *     source 为 null、数据全部来自本机实测（brian2 无官方 NIR 适配，read 按本机服务
 *     自写映射的实测填写，notes 写明）；
 *   - 该轮还没接成的目标（lava-dl / nengo / spinnaker2 / hxtorch / jaxsnn）当时 read
 *     仍是文档表；下一轮（实测第三轮）把其中 nengo / spinnaker2 / jaxsnn 升为实测档。
 *
 * 实测第三轮（2026-12-01，同一数据源 node_support.md + 各后端模块 notes 与模块头）：
 *   - nengo 4.1.0 / spinnaker2 0.8.5 / jaxsnn 0.3.0 升级为实测档（read 以实测为准，
 *     原文档表留在 docsRead 供对照；nengo 是本机服务自研适配，read 扩到 16 类；
 *     spinnaker2 官方映射实测去掉 Conv1d——官方会静默丢弃其边）；
 *   - 新增 brainpy 2.9.0 目标——NIR 官方支持表未收录，source=null、数据全部来自
 *     本机实测（BrainPy 无官方 NIR 适配，read 按本机服务自写映射的实测填写）；
 *   - 没有接成的目标只剩 lava-dl（上游归档、带 NIR 导入的库属 lava-dl）与
 *     hxtorch（需专有编译工具链），measuredNote 逐项写明原因。
 *
 * 实测第四轮（2026-12-02，数据源换成 src/core/nir/backendMatrix.json：由
 * server/scripts/dump_backend_matrix.py 对 16 种节点类型各构造最小图、逐后端
 * 调 check() 实测生成，并有 server/tests/test_backend_matrix.py 防过时）：
 *   - 语义对齐完成后的复测更新了过时的 conditions/diff 文案（snntorch 固定步长
 *     1e-4、sinabs v_leak==0 / r==1、rockpool 参数须为标量、spikingjelly 的
 *     r/w_in/v_leak 约束均已在适配层移除；spyx 的官方换算 bug 已由适配层替换）。
 *
 * 实测第五轮（2026-12-03，静态 read 集合与服务端事实对齐）：
 *   - 逐文件核对 server/spikevis_server/backends/ 源码并重跑 dump_backend_matrix.py
 *     实测，刷新 5 个偏保守的已安装后端 read 集合（共 24 格从不支持改为支持）：
 *     1) norse / snntorch / sinabs / spikingjelly：四个继承 OfficialTorchBackend 且
 *        _ALLOW_GENERIC_FALLBACK=True 的后端在服务端对非神经元节点可走通用 torch 实现
 *        （_torch_exec.py），补齐各自缺失的非神经元类型（Conv1d/AvgPool2d/SumPool2d/
 *        Linear/Scale/Threshold/Delay）；神经元节点仍严格按各自 _KNOWN_TYPES；
 *     2) spyx：刷新为对齐适配后的 _SUPPORTED_TYPES（新增 Linear/Affine/Conv2d/
 *        SumPool2d/LI），并补齐 _check_node 里的参数条件（dt <= tau、SumPool2d padding=0）；
 *     3) jaxsnn：补齐 _cuba_lif_problem 中的 r==1 与 w_in==1 参数条件；
 *     4) rockpool（_ALLOW_GENERIC_FALLBACK=False）、nengo、spinnaker2、brian2、brainpy
 *        经逐格核对已与服务端完全一致；lava-dl（已归档占位）与 hxtorch（服务端未接入）
 *        保持 docs 档原样。
 *
 * 字段约定：读不到/页面未给出的字段写 null，并在 notes 里写明（不猜）。
 */

const CHECKED_AT = '2026-11-30';
// 实测第二/三轮的采数日期（node_support.md 的实测轮次）
const MEASURED_AT = '2026-12-01';
// 实测第五轮的采数日期（dump_backend_matrix.py + 服务端源码逐格对齐）
const MATRIX_AT = '2026-12-03';

/** 各目标读入 NIR 时支持的计算原语集合（示例页 "Supported Primitives" 原文） */
export const NIR_TARGETS = [
  {
    name: 'norse',
    label: 'Norse',
    // 原生适配 8 类 + 非神经元节点由服务端通用 torch 实现支持（_torch_exec.py）
    read: ['Affine', 'Linear', 'Conv1d', 'Conv2d', 'AvgPool2d', 'SumPool2d', 'Flatten', 'Scale', 'Threshold', 'Delay', 'LIF', 'IF', 'CubaLIF'],
    docsRead: ['Conv2d', 'Flatten', 'Affine', 'CubaLIF', 'IF', 'LI', 'LIF', 'SumPool2d'],
    write: ['Conv1d', 'Conv2d', 'Flatten', 'Affine', 'Linear', 'CubaLI', 'CubaLIF', 'IF', 'LI', 'LIF', 'AvgPool2d'],
    measured: {
      version: '1.1.0',
      conditions: {},
      diff: '文档未列 Linear 但实测支持；文档列了 LI 但实测不支持（神经元仅支持 LIF/IF/CubaLIF，不支持 LI/I/CubaLI）；非神经元节点 Conv1d/AvgPool2d/Scale/Threshold/Delay 在服务端由通用 torch 实现执行',
    },
    source: 'https://neuroir.org/docs/examples/norse/nir-conversion/',
    checkedAt: MATRIX_AT,
  },
  {
    name: 'snntorch',
    label: 'snnTorch',
    // 原生适配 8 类 + 非神经元节点由服务端通用 torch 实现支持（_torch_exec.py）
    read: ['Affine', 'Linear', 'Conv1d', 'Conv2d', 'AvgPool2d', 'SumPool2d', 'Flatten', 'Scale', 'Threshold', 'Delay', 'LIF', 'IF', 'CubaLIF'],
    docsRead: ['Conv2d', 'Flatten', 'Affine', 'Linear', 'CubaLIF', 'IF', 'LIF', 'AvgPool2d'],
    write: ['Conv2d', 'Flatten', 'Affine', 'Linear', 'CubaLIF', 'LIF', 'AvgPool2d'],
    measured: {
      version: '1.0.0',
      conditions: { CubaLIF: '要求 dt <= tau_mem 且 dt <= tau_syn（离散系数须在 [0, 1] 内）；r、w_in、v_leak 任意——对齐前实测的固定步长 1e-4 与 r == tau_mem/1e-4 约束已随语义对齐移除' },
      diff: '按请求 dt 显式欧拉离散（beta = 1 − dt/tau），已与 NIR 语义对齐，膜电位以 NIR 原单位上报；2026-12-02 复测：对齐前实测的固定步长 1e-4 离散与 r == tau_mem/1e-4 参数约束已不存在；非神经元节点 Conv1d/SumPool2d/Scale/Threshold/Delay 在服务端由通用 torch 实现执行（神经元仅支持 LIF/IF/CubaLIF）',
    },
    source: 'https://neuroir.org/docs/examples/snntorch/nir-conversion/',
    checkedAt: MATRIX_AT,
  },
  {
    name: 'lava-dl',
    label: 'Lava-DL',
    read: ['Conv2d', 'Flatten', 'Affine', 'Linear', 'CubaLIF', 'IF', 'LIF', 'SumPool2d'],
    write: null, // NIR 页面原文：does not support conversion of any nodes to NIR
    measured: null,
    measuredNote: '本机未实测：上游 lava-dl 已归档停止维护；带 NIR 导入入口的 lava.lib 属于 lava-dl，本机未安装',
    source: 'https://neuroir.org/docs/examples/lava/nir-conversion/',
    archived: true, // 上游 lava-nc/lava-dl 2026-05-13 归档（github.com/lava-nc/lava-dl）
    notes: '转换经 nir-to-lava 库（ImportConfig/LavaLibrary）；上游已归档，仅可用不再维护',
    checkedAt: CHECKED_AT,
  },
  {
    name: 'sinabs',
    label: 'Sinabs',
    // 原生适配 8 类 + 非神经元节点由服务端通用 torch 实现支持（_torch_exec.py）
    read: ['Affine', 'Linear', 'Conv1d', 'Conv2d', 'AvgPool2d', 'SumPool2d', 'Flatten', 'Scale', 'Threshold', 'Delay', 'LIF', 'IF', 'LI'],
    docsRead: ['Conv1d', 'Conv2d', 'Flatten', 'Affine', 'IF', 'LI', 'LIF', 'SumPool2d'],
    write: ['Conv1d', 'Conv2d', 'Flatten', 'Affine', 'IF', 'LI', 'LIF', 'SumPool2d'],
    measured: {
      version: '2.0.3',
      conditions: {
        LIF: '要求 tau > 0（tau 按请求 dt 换算成步数 tau/dt）；v_leak、r、v_reset 任意——对齐前实测的 v_leak == 0 与"tau 按步计"旧口径已随语义对齐移除',
        LI: '要求 tau > 0（tau 按请求 dt 换算成步数 tau/dt）；v_leak 与 r 任意——对齐前实测的 v_leak == 0 且 r == 1 约束已随语义对齐移除',
      },
      diff: '框架原生映射不含 Linear/AvgPool2d/Scale/Threshold/Delay，服务端由通用 torch 实现执行；神经元仅支持 LIF/LI/IF，不支持 CubaLIF/CubaLI/I',
    },
    source: 'https://neuroir.org/docs/examples/sinabs/nir-conversion/',
    checkedAt: MATRIX_AT,
  },
  {
    name: 'rockpool',
    label: 'Rockpool',
    // 实测第二轮：LI 升级为不支持——官方转换把 tau 截成整数（tau.int()，0.02→0），
    // 整图跑出来输出恒 0（静默错结果）；文档表保留在 docsRead 供对照
    read: ['Affine', 'Linear', 'CubaLIF', 'LIF'],
    docsRead: ['Affine', 'Linear', 'CubaLIF', 'LI', 'LIF'],
    write: ['Affine', 'Linear', 'CubaLIF', 'LI', 'LIF'],
    measured: {
      version: '3.1.0',
      conditions: { CubaLIF: '要求 tau_mem/tau_syn > 0（适配层补偿突触输入衰减）；v_leak、r、w_in 任意，逐神经元数组参数可用——对齐前实测的"参数须为标量"约束已随语义对齐移除' },
      diff: '由本机对齐适配接入（rockpool 自家的 LIFNeuronTorch / LIFTorch / LinearTorch 计算神经元）：精确指数解、输入乘 (1 − exp(−dt/τ))，发放判定严格大于（每步至多 1 脉冲）、硬复位到 v_reset，均按 NIR 语义对齐；卷积/池化/Flatten/Scale/Threshold/Delay/I/IF/CubaLI 不在适配类型内；文档列的 LI 实测不可用（不在适配类型内；对齐前官方转换的"tau 被截成整数致输出恒 0"已由适配层替换）',
    },
    source: 'https://neuroir.org/docs/examples/rockpool/nir-conversion/',
    checkedAt: CHECKED_AT,
  },
  {
    name: 'nengo',
    label: 'Nengo',
    // 实测第三轮：升级为实测档——nengo 库内无官方 NIR 适配入口，本机服务自研接入
    // （神经元按 NIR 方程写成 nengo NeuronType 子类）；官方示例页只映射 Affine/LI/LIF，
    // 原文档表留在 docsRead 供对照；read 与 brian2 同表（自研映射覆盖 nir 1.0.8 全部
    // 可导出类型，all_types 图 15 计算节点实测整图通过）
    read: ['Affine', 'Linear', 'Scale', 'Flatten', 'Delay', 'Threshold', 'I', 'IF', 'LI', 'LIF', 'CubaLI', 'CubaLIF', 'Conv1d', 'Conv2d', 'AvgPool2d', 'SumPool2d'],
    docsRead: ['Affine', 'LI', 'LIF'],
    write: ['Affine', 'LI', 'LIF'],
    measured: {
      version: '4.1.0',
      conditions: {},
      diff: '自研适配（nengo 无官方 NIR 入口）：神经元用 Nengo 内置 LIF 同款的 RC 精确指数解离散化（含子步发放时刻记账；NIR 无不应期时记账不改变数值结果），由 nengo.Simulator 按请求 dt 推进；与参考引擎数学同解，实测差异只剩 float64 对 float32 管线的舍入（膜电位最大偏差 ~4e-7，恒流下发放步完全一致——本机跨后端对比中离参照最近）；IF 每步至多记一个峰（NIR 0/1 约定，Nengo 内置可一步多峰）；不复刻内置 min_voltage=0 整流（负输入时内置会剪、这里不剪）；无状态节点走参考引擎同款 numpy 前向；全程 CPU，适合神经元 ≤ 数千、步数 ≤ 数百',
    },
    source: 'https://neuroir.org/docs/examples/nengo/nir-conversion/',
    notes: '库内没有官方 NIR 适配入口（官网示例页只是手写示例代码，仅映射 Affine/LI/LIF，本机适配参考其思路、映射完整重写）；加载与运行经本机服务（uv run spikevis-server），无通用 Python 加载代码',
    checkedAt: MEASURED_AT,
  },
  {
    name: 'spinnaker2',
    label: 'SpiNNaker2',
    // 实测第三轮：升级为实测档——经独立环境子进程运行（server/envs/spinnaker2，
    // 上游把 nir 钉在 1.0.4）；官方映射实测去掉 Conv1d（官方会静默丢弃其边，静默
    // 错结果风险，判不支持）；官方文档表留在 docsRead 供对照
    read: ['Affine', 'Linear', 'Conv2d', 'Flatten', 'SumPool2d', 'LIF', 'IF', 'CubaLIF'],
    docsRead: ['Conv1d', 'Conv2d', 'Flatten', 'Affine', 'Linear', 'CubaLIF', 'IF', 'LIF', 'SumPool2d'],
    write: null, // NIR 页面原文：This library does not support conversion of any nodes to NIR
    measured: {
      version: '0.8.5',
      conditions: {},
      diff: '硬件语义：权重定点（floor(|w|) 取整，|w|<1 一律变 0、上限 127；scale_weights 预缩放默认关）、输入只认脉冲（data>0 折一个脉冲、幅度丢弃、一步投递延迟）、指数积分（alpha=exp(−dt/τ)）、减法复位；CubaLIF 带 1 步不应期；结构约束：图必须以"神经元 → Output"结尾、脉冲源不能直连神经元、不能连续两层权重层；无芯片与 s2-sim2 仿真器（私有仓库，本机拉不到）时走上游自带的 Brian2 回退仿真；经独立环境子进程运行（nir 1.0.4），主环境写的 v_reset 字段需剔除后解析、CubaLI 在该环境不存在',
    },
    source: 'https://neuroir.org/docs/examples/spinnaker2/import/',
    notes: '库 py-spinnaker2（导入名 spinnaker2，pyproject 按 GitLab 源安装，国内镜像无包）；加载与运行经本机服务拉起的独立环境子进程（server/envs/spinnaker2/.venv）；硬件平台写回 NIR 无意义',
    checkedAt: MEASURED_AT,
  },
  {
    name: 'spyx',
    label: 'Spyx',
    // 实测第五轮：read 已刷新为对齐适配后的 _SUPPORTED_TYPES（spyx.py）——
    // 线性/卷积/池化与 LI 在单输入单输出线性链内可用；Conv1d/AvgPool2d/Scale/
    // Delay/Threshold/I/CubaLI 仍不支持；官方文档表留在 docsRead 供对照
    read: ['Linear', 'Affine', 'Conv2d', 'SumPool2d', 'Flatten', 'LIF', 'LI', 'IF', 'CubaLIF'],
    docsRead: ['Conv2d', 'Flatten', 'Affine', 'Linear', 'CubaLIF', 'IF', 'LIF', 'SumPool2d'],
    write: ['Conv2d', 'Flatten', 'Affine', 'Linear', 'CubaLIF', 'IF', 'LI', 'LIF', 'SumPool2d', 'Threshold'],
    measured: {
      version: '0.1.20',
      conditions: {
        LIF: '要求 tau > 0 且 dt <= tau（显式欧拉 beta = 1 − dt/tau 须在 [0, 1] 内）',
        LI: '要求 tau > 0 且 dt <= tau（显式欧拉 beta = 1 − dt/tau 须在 [0, 1] 内）',
        CubaLIF: '要求 tau_mem、tau_syn > 0 且 dt <= tau_mem、dt <= tau_syn（alpha/beta 须在 [0, 1] 内）',
        SumPool2d: '不支持非零 padding（要求 padding == (0, 0)）',
      },
      diff: '由本机对齐适配接入（spyx.nn LIF/IF/LI/CuBaLIF，jax/haiku）：按欧拉折算离散（beta = 1 − dt/τ），r、v_leak、v_reset、单脉冲严格大于、硬复位均按 NIR 语义对齐（官方换算"权重乘 dt/tau_syn、忽略 r 与 v_leak"以及 Linear/Affine/Conv2d 后面不是 CubaLIF 时必崩的 UnboundLocalError 已由适配层替换）；只接单输入单输出线性链（分支/扇入/回边不支持）；不支持 Conv1d/AvgPool2d/Scale/Delay/Threshold/I/CubaLI',
    },
    source: 'https://neuroir.org/docs/examples/spyx/conversion/',
    checkedAt: MATRIX_AT,
  },
  {
    name: 'hxtorch',
    label: 'hxtorch',
    read: ['Linear', 'CubaLI', 'CubaLIF'],
    write: ['Linear', 'CubaLI', 'CubaLIF'],
    measured: null,
    measuredNote: '本机未实测：需专有编译工具链，本机装不了',
    source: 'https://neuroir.org/docs/examples/hxtorch/nir-conversion/',
    checkedAt: CHECKED_AT,
  },
  {
    name: 'jaxsnn',
    label: 'jaxsnn',
    // 实测第三轮：升级为实测档——官方入口 jaxsnn.event.from_nir（事件驱动）；
    // read 与官方文档表一致，但 LIF/IF/Affine 等官方映射一律 NotImplementedError
    read: ['Linear', 'CubaLIF'],
    docsRead: ['Linear', 'CubaLIF'],
    write: ['Linear', 'CubaLIF'],
    measured: {
      version: '0.3.0',
      conditions: {
        CubaLIF: '参数须全层均匀（官方只读每层 [0] 元素，非同质层会静默错结果）、r == 1、w_in == 1，且 tau_mem/tau_syn 只允许 1 或 2（官方解析解 lax.switch 只有两支）',
      },
      diff: '事件驱动：时间连续、无固定步长，事件间用矩阵指数精确解；官方把 NIR 的 tau 乘 1e-3（毫秒数值读成秒），发放门槛由 ttfs 解析解决定；输入只认脉冲（data>0 折一个事件、幅度丢弃，每脉冲电荷=突触权重，NIR 的 w_in 被忽略）；权重朝向与 NIR 规范相反（官方按 (入,出) 索引，本机服务在深拷贝上把 Linear.weight 转置后再喂官方导入）；输出队列混有消费的输入回声，真发放按 internal&idx>=0&time<t_max 过滤；膜电位不可观测（无状态轨迹）；dt 只经输入时间戳/t_max/输出分 bin 进入',
    },
    source: 'https://neuroir.org/docs/examples/jaxsnn/nir-conversion/',
    checkedAt: MATRIX_AT,
  },
  {
    name: 'spikingjelly',
    label: 'SpikingJelly',
    // NIR 官方支持表未收录该框架：原生适配 9 类 + 非神经元节点（SumPool2d/Scale/
    // Threshold/Delay）在服务端由通用 torch 实现执行（_torch_exec.py）；神经元仅
    // 支持 LIF/IF/CubaLIF，不支持 LI/I/CubaLI
    read: ['Affine', 'Linear', 'Conv1d', 'Conv2d', 'AvgPool2d', 'SumPool2d', 'Flatten', 'Scale', 'Threshold', 'Delay', 'LIF', 'IF', 'CubaLIF'],
    docsRead: null,
    write: null,
    measured: {
      version: '2.1.0',
      conditions: {
        LIF: '要求 tau/dt > 1 且 tau、v_threshold、v_reset 全库均匀；r 与 v_leak 任意——对齐前实测的 r==1 或 r==tau/dt、v_leak==v_reset 约束已随语义对齐移除',
        IF: '要求 v_threshold 与 v_reset 全库均匀；r 与 dt 任意——对齐前实测的 r == 1/dt 约束已随语义对齐移除',
        CubaLIF: '要求 tau_syn 与 tau_mem >= dt，且各自与 v_threshold、v_reset 全库均匀；r、w_in、v_leak 任意——对齐前实测的 r==tau_mem/dt、w_in==tau_syn/dt、v_leak==0 约束已随语义对齐移除',
      },
      diff: '按欧拉折算离散（每步 decay = 1 − dt/τ），与参考引擎的精确指数解有系统差（实测膜电位最大相对差约 2.5e-2、脉冲数相同）；对齐适配的参数约束不满足时该节点拒绝转换；非神经元节点 SumPool2d/Scale/Threshold/Delay 在服务端由通用 torch 实现执行（神经元仅支持 LIF/IF/CubaLIF）',
    },
    source: null, // NIR 官方支持表未收录该框架
    notes: '官方入口 spikingjelly.activation_based.nir_exchange.import_from_nir（2.x 起从 nir 子包改为 nir_exchange，需可选依赖 spikingjelly[nir]）；支持节点按本机逐节点实测填写',
    checkedAt: MATRIX_AT,
  },
  {
    name: 'brian2',
    label: 'Brian2',
    // Brian2 无官方 NIR 适配入口：read 按本机服务自写映射（覆盖 nir 1.0.8 全部可导出
    // 节点类型）的逐节点实测填写，全类型图（15 计算节点）实测整图通过
    read: ['Affine', 'Linear', 'Scale', 'Flatten', 'Delay', 'Threshold', 'I', 'IF', 'LI', 'LIF', 'CubaLI', 'CubaLIF', 'Conv1d', 'Conv2d', 'AvgPool2d', 'SumPool2d'],
    docsRead: null,
    write: null,
    measured: {
      version: '2.9.0',
      conditions: {},
      diff: '由本机服务自写映射接入（Brian2 无官方 NIR 适配）：神经元交给 Brian2 自己的欧拉积分器（显式固定 euler；与参考引擎的精确指数解不同，差异如实保留），无状态节点按参考引擎同款 numpy 前向路由；回边一步延迟；net.run 每步每波次有固定开销，适合神经元数千以内、步数百步以内的图',
    },
    source: null, // NIR 官方支持表未收录该框架
    notes: '没有官方 NIR 适配入口，本条目按本机服务自写映射的实测填写；加载与运行经本机服务（uv run spikevis-server），无通用 Python 加载代码',
    checkedAt: MEASURED_AT,
  },
  {
    name: 'brainpy',
    label: 'BrainPy',
    // 实测第三轮新增：BrainPy 无官方 NIR 适配，由本机服务自写映射接入（与 brian2 同表：
    // 覆盖 nir 1.0.8 全部可导出类型，all_types 图 15 计算节点实测整图通过）
    read: ['Affine', 'Linear', 'Scale', 'Flatten', 'Delay', 'Threshold', 'I', 'IF', 'LI', 'LIF', 'CubaLI', 'CubaLIF', 'Conv1d', 'Conv2d', 'AvgPool2d', 'SumPool2d'],
    docsRead: null,
    write: null,
    measured: {
      version: '2.9.0',
      conditions: {},
      diff: '由本机服务自写映射接入（BrainPy 无官方 NIR 适配）：神经元交给 BrainPy 自己的积分器（bp.odeint 显式固定 euler；2.9 的默认也是 euler），方程按 NIR 连续形式书写，与参考引擎的精确指数解有 O(dt) 框架差（实测 LIF 首步 0.075 vs 0.0732，dt 减半差减半，差异如实保留）；输入按步内恒定电流直喂方程；发放判定严格大于、硬复位（CubaLIF 只复位膜电位）；回边一步延迟；无状态节点按参考引擎同款 numpy 前向路由；经独立环境子进程执行（其 jax 版本与主环境互斥，首次启动约 2s）',
    },
    source: null, // NIR 官方支持表未收录该框架
    notes: '没有官方 NIR 适配入口，本条目按本机服务自写映射的实测填写；加载与运行经本机服务（uv run spikevis-server）拉起的独立环境子进程（server/envs/brainpy/.venv）',
    checkedAt: MEASURED_AT,
  },
];

/** 按名查目标（找不到返回 null） */
export function getNirTarget(name) {
  return NIR_TARGETS.find((t) => t.name === name) || null;
}

/** 图骨架类型：示例页的 read 集合不含它们，任何目标都视为支持 */
const STRUCTURAL_TYPES = new Set(['Input', 'Output', 'NIRGraph']);

/**
 * checkTargetSupport(doc, target) -> { ok, supported, unsupported }
 *
 * doc：NirDocument（doc.graph.children 节点记录，见 core/nir/read.js 的结构），
 *      递归 NIRGraph 子图；子图内节点路径用 '.' 连接（如 'block.lif'）。
 * target：目标名（NIR_TARGETS 的 name）或目标对象本身（须含 read 数组）。
 *
 * 返回：
 *   ok          = unsupported 为空；
 *   supported   = 支持的节点路径（计算原语在 target.read 里，或 Input/Output/NIRGraph 结构件）；
 *   conditional = [{ node, type, condition }]：类型受支持但带参数条件的节点（见 measured.conditions）；
 *   unsupported = [{ node: 路径, type: 节点类型 }]；
 *   basis       = 'measured'（本机真框架实测）或 'docs'（仅官方支持表）。
 *
 * 纯读取，不改文档；target 名不存在抛 TypeError（调用方应先用 getNirTarget 判定）。
 */
export function checkTargetSupport(doc, target) {
  const spec = typeof target === 'string' ? getNirTarget(target) : target;
  if (!spec || !Array.isArray(spec.read)) {
    throw new TypeError(`checkTargetSupport: 未知目标 ${String(target)}（应为 NIR_TARGETS 的 name 或含 read 数组的对象）`);
  }
  const readSet = new Set(spec.read);
  const conditions = (spec.measured && spec.measured.conditions) || {};
  const supported = [];
  const conditional = [];
  const unsupported = [];
  const walk = (graph, prefix) => {
    for (const [name, node] of Object.entries(graph.children || {})) {
      const path = prefix ? `${prefix}.${name}` : name;
      if (!node || typeof node.type !== 'string') {
        unsupported.push({ node: path, type: node && node.type ? String(node.type) : '(missing)' });
        continue;
      }
      if (node.type === 'NIRGraph') {
        supported.push(path);
        walk(node, path); // 递归子图
        continue;
      }
      if (STRUCTURAL_TYPES.has(node.type) || readSet.has(node.type)) {
        supported.push(path);
        if (conditions[node.type]) conditional.push({ node: path, type: node.type, condition: conditions[node.type] });
      } else {
        unsupported.push({ node: path, type: node.type });
      }
    }
  };
  if (doc && doc.graph) walk(doc.graph, '');
  return {
    ok: unsupported.length === 0,
    supported,
    conditional,
    unsupported,
    // 数据依据：'measured' = 本机真框架逐节点实测；'docs' = 仅官方支持表
    basis: spec.measured ? 'measured' : 'docs',
  };
}
