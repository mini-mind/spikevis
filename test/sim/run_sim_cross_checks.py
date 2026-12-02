#!/usr/bin/env python3
"""仿真引擎跨实现对拍总跑批。

流程（本脚本驱动，全部自动）：
 1. 跑 gen_sim_models.py 生成对拍模型（幂等，种子固定）；
 2. 按种子 20261130 生成每个模型的固定输入，写 <模型>.input.json/.bin；
 3. 跑 node --test test/sim/nirSim.test.mjs（节点测试套件会顺便把 JS 引擎的输出
    落到 test/output/sim/：<模型>.js.json+.js.bin（全部节点）、<模型>.jsdata.h5
    （NIRData）、<模型>.mut-*.json+.bin（阴性对照的变异引擎输出））；
 4. 用 numpy 独立参照（reference_sim.py）算每个模型，与 JS 逐节点比对。

判据（跑前写死，不得因结果放宽）：
 - 一致性：全部节点的 output 与 v 逐元素 max|a−b| / max(1, max|b|) ≤ 1e-5；
 - 求值顺序：JS 与参照的拓扑序逐位一致；
 - 阴性对照（把 JS 语义改错；dt2/resetsub/ge 差异必须 > 1e-3，input-unscaled 必须
   > 1.0 即相对判据 1e-3 的放大倍数 > 1e3）：
     dt2             把 JS 的 dt 改成两倍；
     resetsub        把发放后的硬复位改成减阈值；
     ge              把"严格大于"改成"大于等于"（神经元发放判定与 Threshold 节点）；
     input-unscaled  把输入项的 (1−a) 系数与 I/IF 的 ·dt 全部删掉（退回"R·x 当每步
                     电荷"的错误语义），神经元的 v/i 轨迹必须整体偏离；
 - 对照活性（判据抓得到的前提）：有脉冲神经元的模型必须真的发放；
   all_types_sim 里 IF 的 v 必须精确撞上阈值、Threshold 节点输入必须精确等于阈值
   （否则 ge 对照不成立，按 bug 处理而不是放宽判据）；
 - NIRData 往返：官方 nir.read_data 读回 JS 写的 .h5，与 JS 引擎自身的 records 比：
   形状必须一致、数值逐位相等（float32 落盘往返不应有舍入），dt 属性一致。

任一步失败退出码非 0。
"""

import json
import os
import subprocess
import sys

import numpy as np

import nir

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, 'test', 'output', 'sim')
sys.path.insert(0, HERE)

import reference_sim as ref  # noqa: E402

DT = 0.002
STEPS = 40
INPUT_SEED = 20261130
REL_TOL = 1e-5        # 一致性判据（跑前写死）
NEG_MIN = 1e-3        # 阴性对照必须超过的差异（跑前写死）
NEG_MIN_UNSCALED = 1.0  # input-unscaled 对照必须超过的差异（放大倍数 >1e3，跑前写死）

MODELS = ['sample_chain', 'cuba_conv', 'all_types_sim', 'recurrent', 'nonsquare_conv']
CONTROLS = ['dt2', 'resetsub', 'ge', 'input-unscaled']
NEURON_TYPES = ('I', 'IF', 'LI', 'LIF', 'CubaLI', 'CubaLIF')
SPIKING = ('IF', 'LIF', 'CubaLIF')
TIME_DEPENDENT = ('LI', 'LIF', 'CubaLI', 'CubaLIF', 'Delay')


def graph_root(graph):
    return graph['graph'] if ('graph' in graph and 'type' not in graph) else graph


def node_of(graph, qualified_name):
    """展平限定名 → 文档节点（子图名点号展开）。"""
    node = graph_root(graph)
    for p in qualified_name.split('.'):
        node = node['children'][p]
    return node


def type_of(graph, qualified_name):
    return node_of(graph, qualified_name)['type']


def input_spec(model, name, shape, rng):
    """每个模型每个 Input 节点的取值配方（确定性；种子由调用方固定）。
    返回 (base(i), spike(t) -> bool, spike_amp, noise_per_channel)。"""
    n = int(np.prod(shape))
    if model == 'sample_chain':
        base = lambda i: 0.5 + 0.1 * i          # noqa: E731
        spike = lambda t: t % 7 == 3            # noqa: E731
        amp, noise = 1.2, True
    elif model == 'cuba_conv':
        base = lambda i: 0.2 + 0.02 * i         # noqa: E731
        spike = lambda t: t % 5 == 2            # noqa: E731
        amp, noise = 1.0, True
    elif model == 'all_types_sim':
        if name == 'in4':
            # 精确取值：0.8 与 Threshold 阈值相等（ge 阴性对照的触发点）
            base = lambda i: [0.3, 0.8, 0.8, 0.5][i]  # noqa: E731
            spike = lambda t: t % 9 == 4         # noqa: E731
            amp, noise = 0.6, False
        elif name == 'in3':
            # 精确 1.0：IF(r=1, thr=2) 的 v 会精确走到 2.0 == 阈值
            base = lambda i: 1.0                 # noqa: E731
            spike = lambda t: False              # noqa: E731
            amp, noise = 0.0, False
        elif name == 'in2':
            base = lambda i: 0.9                 # noqa: E731
            spike = lambda t: False              # noqa: E731
            amp, noise = 0.0, False
        elif name == 'in2x4':
            base = lambda i: 0.2 + 0.05 * i      # noqa: E731
            spike = lambda t: t % 6 == 4         # noqa: E731
            amp, noise = 0.9, True
        elif name == 'in1x5':
            base = lambda i: 0.3 + 0.02 * i      # noqa: E731
            spike = lambda t: t % 8 == 5         # noqa: E731
            amp, noise = 1.1, True
        else:
            raise AssertionError(f'all_types_sim 出现未计划的 Input 节点 {name}')
    elif model == 'recurrent':
        # 基值压在阈值之下，让膜电位经历亚阈值积累（否则每步都发放，tau 不起作用，
        # dt 阴性对照抓不到东西）；偶发强脉冲触发发放
        base = lambda i: 0.15 + 0.05 * i        # noqa: E731
        spike = lambda t: t % 6 == 2            # noqa: E731
        amp, noise = 1.0, True
    elif model == 'nonsquare_conv':
        base = lambda i: 0.2 + 0.01 * i         # noqa: E731
        spike = lambda t: t % 5 == 1            # noqa: E731
        amp, noise = 0.8, True
    else:
        raise AssertionError(f'未知模型 {model}')

    noise_arr = np.round(rng.uniform(0.0, 0.05, size=(n,)), 3) if noise else np.zeros(n)
    return base, spike, amp, noise_arr


def generate_inputs():
    """按固定种子给每个模型生成输入；返回 {模型: (dt, steps, {名: float32 数组})}。"""
    rng = np.random.default_rng(INPUT_SEED)
    all_inputs = {}
    for model in MODELS:
        graph = ref.load_graph(os.path.join(OUT, f'{model}.nir'))
        cp = ref.compile_ref(graph)
        inputs = {}
        for name in cp['order']:
            if cp['nodes'][name]['type'] != 'Input' or '.' in name:
                continue  # 只喂根层 Input；子图内部 Input 由外部边映射供数
            shape = cp['shape_out'][name]
            n = int(np.prod(shape))
            base, spike, amp, noise = input_spec(model, name, shape, rng)
            arr = np.zeros(STEPS * n, dtype=np.float32)
            for t in range(STEPS):
                for i in range(n):
                    arr[t * n + i] = base(i) + noise[i] + (amp if spike(t) else 0.0)
            inputs[name] = arr
        all_inputs[model] = (DT, STEPS, inputs)
    return all_inputs


def write_inputs(all_inputs):
    for model, (dt, steps, inputs) in all_inputs.items():
        json_path = os.path.join(OUT, f'{model}.input.json')
        bin_path = os.path.join(OUT, f'{model}.input.bin')
        blobs = []
        spec = {}
        offset = 0
        for name in inputs:  # json 的键序即拼接序
            arr = np.asarray(inputs[name], dtype=np.float32)
            blobs.append(arr)
            spec[name] = {'shape': list(arr.shape), 'offset': offset, 'count': int(arr.size)}
            offset += int(arr.size)
        np.concatenate(blobs).tofile(bin_path)
        meta = {'dt': dt, 'steps': steps, 'bin': os.path.basename(bin_path), 'inputs': spec}
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(meta, f, indent=1)


def run(cmd):
    """跑外部命令并原样回显输出；启动时记录 pid（进程纪律）。"""
    print('+', ' '.join(cmd))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(f'  (pid={proc.pid})')
    out, _ = proc.communicate()
    print(out, end='')
    return proc.returncode


def load_js_output(model, suffix=''):
    """读 <模型><suffix>.js.json/.bin → (meta, records)。"""
    with open(os.path.join(OUT, f'{model}{suffix}.js.json'), 'r', encoding='utf-8') as f:
        meta = json.load(f)
    raw = np.fromfile(os.path.join(OUT, f'{model}{suffix}.js.bin'), dtype=np.float32)
    records = {}
    for name, spec in meta['records'].items():
        rec = {'shape': list(spec['shape'])}
        for key in ('output', 'v'):
            if key in spec:
                seg = raw[spec[key]['offset']:spec[key]['offset'] + spec[key]['count']]
                rec[key] = seg.copy()
        records[name] = rec
    return meta, records


def rel_err(a, b):
    """判据量：max|a−b| / max(1, max|b|)。"""
    denom = max(1.0, float(np.max(np.abs(b))))
    return float(np.max(np.abs(a - b))) / denom


def compare_records(js_records, ref_records, label):
    """按判据逐节点比 output/v；返回 (最大相对差, 明细列表)。"""
    worst = 0.0
    details = []
    js_names = sorted(js_records.keys())
    ref_names = sorted(ref_records.keys())
    if js_names != ref_names:
        details.append(f'{label}: 节点集合不一致 js={js_names} ref={ref_names}')
        return float('inf'), details
    for name in js_names:
        jr, rr = js_records[name], ref_records[name]
        if list(jr['shape']) != list(rr['shape']):
            details.append(f'{label}/{name}: 形状不一致 js={jr["shape"]} ref={rr["shape"]}')
            worst = float('inf')
            continue
        for key in ('output', 'v'):
            if (key in jr) != (key in rr):
                details.append(f'{label}/{name}: {key} 只在一侧存在')
                worst = float('inf')
                continue
            if key not in jr:
                continue
            e = rel_err(jr[key].astype(np.float64), rr[key].astype(np.float64))
            worst = max(worst, e)
            if e > REL_TOL:
                details.append(f'{label}/{name}.{key}: rel={e:.3e} 超判据')
    return worst, details


def flatten_graph_data(gd, prefix=''):
    """官方 NIRGraphData → {限定名: NIRNodeData}。"""
    out = {}
    for name, node in gd.nodes.items():
        q = f'{prefix}.{name}' if prefix else name
        if hasattr(node, 'nodes'):
            out.update(flatten_graph_data(node, q))
        else:
            out[q] = node
    return out


def check_nirdata_roundtrip(model, dt, ref_records):
    """官方 nir.read_data 读回 JS 写的 NIRData 文件，核对形状/数值/dt。"""
    path = os.path.join(OUT, f'{model}.jsdata.h5')
    gd = nir.read_data(path)
    flat = flatten_graph_data(gd)
    problems = []
    expected = sorted(k for k in ref_records)
    if sorted(flat.keys()) != expected:
        problems.append(f'{model}: NIRData 节点集合不一致 got={sorted(flat.keys())} want={expected}')
        return problems
    for name, node in flat.items():
        rr = ref_records[name]
        n = int(np.prod(rr['shape']))
        obs = node.observables
        if 'output' not in obs:
            problems.append(f'{model}/{name}: 缺 output 观测量')
            continue
        tg = obs['output']
        if tuple(tg.data.shape) != (1, STEPS, n):
            problems.append(f'{model}/{name}: output 形状 {tg.data.shape} != (1,{STEPS},{n})')
            continue
        if abs(float(tg.dt) - dt) > 0:
            problems.append(f'{model}/{name}: dt 属性 {tg.dt} != {dt}')
        got = np.asarray(tg.data, dtype=np.float32).reshape(STEPS, n)
        want = rr['output'].reshape(STEPS, n)
        if not np.array_equal(got, want):
            d = float(np.max(np.abs(got.astype(np.float64) - want.astype(np.float64))))
            problems.append(f'{model}/{name}: output 往返数值不完全相等 (max|d|={d:.3e})')
        if 'v' in rr:
            if 'v' not in obs:
                problems.append(f'{model}/{name}: 缺 v 观测量')
                continue
            got_v = np.asarray(obs['v'].data, dtype=np.float32).reshape(STEPS, n)
            want_v = rr['v'].reshape(STEPS, n)
            if not np.array_equal(got_v, want_v):
                problems.append(f'{model}/{name}: v 往返数值不完全相等')
    return problems


def main():
    failures = []
    rows = []  # (model, 一致性 rel, 对照名|None, 对照 rel|None, 放大倍数|None)

    # 1. 生成模型
    if run([sys.executable, os.path.join(HERE, 'gen_sim_models.py')]) != 0:
        failures.append('gen_sim_models.py 失败')

    # 2. 生成固定输入
    all_inputs = generate_inputs()
    write_inputs(all_inputs)
    print(f'inputs written (seed={INPUT_SEED}, dt={DT}, steps={STEPS})')

    # 3. node 测试套件（含 JS 引擎输出落盘）
    if run(['node', '--test', os.path.join(HERE, 'nirSim.test.mjs')]) != 0:
        failures.append('node --test test/sim/nirSim.test.mjs 失败')

    # 4. 逐模型：参照仿真 + 与 JS 比对 + NIRData 往返 + 阴性对照
    for model in MODELS:
        model_path = os.path.join(OUT, f'{model}.nir')
        graph = ref.load_graph(model_path)
        dt, steps, inputs = all_inputs[model]
        records = ref.simulate(graph, dt, steps, {k: v.copy() for k, v in inputs.items()})

        types = {k: type_of(graph, k) for k in records}
        spiking_names = [k for k, t in types.items() if t in SPIKING]
        spike_total = sum(int(np.count_nonzero(records[k]['output'] > 0.5)) for k in spiking_names)
        has_time = any(t in TIME_DEPENDENT for t in types.values())

        # 4a. 对照活性前置检查
        if model == 'nonsquare_conv':
            if spiking_names:
                failures.append(f'{model}: 不应有脉冲神经元，却找到 {spiking_names}')
            if any('v' in records[k] for k in records):
                failures.append(f'{model}: 纯卷积模型不应有 v 记录')
        else:
            if spike_total == 0:
                failures.append(f'{model}: 全程无发放，resetsub/ge 阴性对照不成立（配置 bug）')

        if model == 'all_types_sim':
            # ge 对照成立的前提：IF 的 v 精确撞阈值、Threshold 节点输入精确等于阈值
            v_if = records.get('if1', {}).get('v')
            thr_if = ref.field_f32_flat(node_of(graph, 'if1'), 'v_threshold')
            if v_if is None or not np.any(np.isin(v_if, np.unique(thr_if))):
                failures.append('all_types_sim: if1 的 v 没有精确撞上阈值，ge 对照不成立')
            thr_in = records.get('delay1', {}).get('output')
            thr_val = ref.field_f32_flat(node_of(graph, 'thr1'), 'threshold')
            if thr_in is None or not np.any(thr_in == thr_val[0]):
                failures.append('all_types_sim: thr1 的输入没有精确等于阈值，ge 对照不成立')

        # 4b. 与 JS 引擎比对（判据 ≤ 1e-5）
        meta, js_records = load_js_output(model)
        ref_order = ref.compile_ref(graph)['order']
        if meta.get('order') is not None and list(meta['order']) != ref_order:
            failures.append(f'{model}: JS 与参照的求值顺序不一致')
        worst, details = compare_records(js_records, records, model)
        rows.append((model, worst, None, None, None))
        if worst > REL_TOL:
            failures.append(f'{model}: JS vs 参照 最大相对差 {worst:.3e} > {REL_TOL:.0e}')
            failures.extend(details[:10])

        # 4c. NIRData 往返（官方 read_data 读回 JS 写的文件，须与 JS 数据逐位一致）
        failures.extend(check_nirdata_roundtrip(model, dt, js_records))

        # 4d. 阴性对照：变异 JS vs 原参照，必须 > 1e-3
        for control in CONTROLS:
            if control == 'dt2' and not has_time:
                print(f'  [{model}] 对照 {control}: 模型无时间常数/延迟，dt 不影响，跳过')
                continue
            if control == 'resetsub' and model == 'nonsquare_conv':
                print(f'  [{model}] 对照 {control}: 无脉冲神经元，跳过')
                continue
            if control == 'resetsub' and spike_total == 0:
                print(f'  [{model}] 对照 {control}: 全程无发放，跳过')
                continue
            if control == 'ge' and not any(t == 'Threshold' for t in types.values()):
                # ge 只在含 Threshold 节点（或工程出的精确等值点）的模型上可观测；
                # 其余模型上严格大于与大于等于的轨迹逐位相同，对照为空，跳过
                print(f'  [{model}] 对照 {control}: 模型无 Threshold 节点/精确等值点，对照为空，跳过')
                continue
            if control == 'input-unscaled' and not any(t in NEURON_TYPES for t in types.values()):
                print(f'  [{model}] 对照 {control}: 模型无神经元节点，跳过')
                continue
            if not os.path.exists(os.path.join(OUT, f'{model}.mut-{control}.js.json')):
                failures.append(f'{model}: 缺阴性对照输出 mut-{control}')
                continue
            _, mut_records = load_js_output(model, f'.mut-{control}')
            diff, _ = compare_records(mut_records, records, f'{model}/mut-{control}')
            need = NEG_MIN_UNSCALED if control == 'input-unscaled' else NEG_MIN
            rows.append((model, worst, control, diff, diff / NEG_MIN))
            if not diff > need:
                failures.append(
                    f'{model}: 阴性对照 {control} 最大差异 {diff:.3e} 未超过 {need:.0e}（判据抓不到）')

    # 汇总表
    print('\n===== 对拍结果（判据：一致 ≤ 1e-5；dt2/resetsub/ge > 1e-3；input-unscaled > 1.0） =====')
    print(f'{"model":<18}{"一致 rel=max":>16}{"对照":>10}{"对照 rel=max":>16}{"放大倍数":>10}')
    for model, worst, control, diff, amplify in rows:
        if control is None:
            print(f'{model:<18}{worst:>16.3e}{"-":>10}')
        else:
            print(f'{model:<18}{worst:>16.3e}{control:>10}{diff:>16.3e}{"×%.0f" % amplify:>10}')

    print()
    if failures:
        print('CROSS CHECKS FAILED:')
        for f in failures:
            print(' -', f)
        return 1
    print('ALL SIM CROSS CHECKS PASSED')
    return 0


if __name__ == '__main__':
    sys.exit(main())
