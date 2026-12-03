# spikevis-server

仿真服务：把浏览器界面发来的 NIR 图交给多个脉冲网络框架真跑，输入输出统一走官方 NIRData。没有鉴权（同 ComfyUI：启动即用，缺省只有本机能访问）；网页只以同源方式使用它（`--static` 托管网页，或仓库根的 Docker 一体镜像）。

## 安装

```bash
cd server
uv sync                            # 服务 + 全部可选后端 + 解码脚本组 + 测试
# 测试：.venv/bin/python -m pytest tests
cd envs/brainpy && uv sync         # 与主环境依赖互斥的两个后端，各自一个环境
cd ../spinnaker2 && uv sync
```

`reference` 后端是纯 numpy 参照实现，随服务自带，永远可用。

## 启动

```bash
uv run spikevis-server --port 8765 --static ../dist    # 同源托管网页，推荐
# 常用参数：
#   --host 0.0.0.0     缺省 127.0.0.1 只给本机；Docker 镜像里显式对外监听
#   --static <dir>     同时托管 pnpm build 的 dist/，打开 http://127.0.0.1:8765/spikevis/
#   --allow-custom     允许 /run 带 custom 节点模块（默认 403 拒绝）
#   --backends norse,snntorch   只加载指定后端
#   --device cpu       执行设备（默认 cpu；服务纪律是不动显卡）
```

一体镜像（网页 + 服务 + 常用后端）：在仓库根 `docker build -t spikevis .`，`docker run --rm -p 8765:8765 spikevis`。要带上 Spyx、jaxsnn、BrainPy、SpiNNaker2 这四个体积大的后端，构建时加 `--build-arg FULL=1`。

启动会打印 `PID`、监听地址。停服务只按打印的 PID 发信号（不要 pkill）。

## 三个 curl 示例

```bash

# 1) 能力表：哪些后端装上了
curl -s http://127.0.0.1:8765/capabilities

# 2) 检查某张 .nir 图在某后端的支持情况
python3 -c 'import base64,sys;print(base64.b64encode(open("public/samples/sample.nir","rb").read()).decode())' > /tmp/nir.b64
curl -s -X POST -H "Content-Type: application/json" \
  -d "{\"nir\":\"$(cat /tmp/nir.b64)\",\"backend\":\"norse\"}" \
  http://127.0.0.1:8765/check

# 3) 跑 100 步并把结果导出成官方 NIRData（HDF5）
python3 - <<'PY' > /tmp/run.json
import base64, json
import numpy as np
nir_b64 = base64.b64encode(open("public/samples/sample.nir","rb").read()).decode()
rng = np.random.default_rng(20261130)
data = (rng.random((1,100,4)) < 0.05).astype("<f4")
payload = {"nir": nir_b64, "backend": "reference", "dt": 0.001, "steps": 100,
           "inputs": {"input": base64.b64encode(data.tobytes()).decode()}}
print(json.dumps(payload))
PY
curl -s -X POST -H "Content-Type: application/json" \
  -d @/tmp/run.json http://127.0.0.1:8765/run | head -c 300
curl -s -X POST -H "Content-Type: application/json" \
  -d @/tmp/run.json -o /tmp/run-data.hdf5 http://127.0.0.1:8765/export-data
python3 -c "import nir; d=nir.read_data('/tmp/run-data.hdf5'); print(list(d.nodes))"
```

## 接口（冻结契约）

| 路由 | 方法 | 说明 |
|---|---|---|
| `/health` | GET | 存活探测，无鉴权 → `{ok, version}` |
| `/capabilities` | GET | 后端能力表；未安装的后端 `installed:false`，不报错 |
| `/check` | POST | `{nir, backend}` → 真试用该后端导入，报逐节点 `supported` / `unsupported` |
| `/run` | POST | `{nir, backend, dt, steps, inputs, probes?, timeout_s?}` → 逐步仿真记录 + `notes` |
| `/export-data` | POST | 同 `/run` 请求 → 响应体直接是 NIRData HDF5（`nir.read_data` 可读） |

接口没有鉴权；错误统一 `{error:{code,message,detail?}}`。
规模守卫：`steps*总神经元数 > 2e7` → 413 `too-large`。
并发：同一时刻只跑一个任务，其余按 `timeout_s` 排队，超时 503 `busy`。

### /run 请求字段

- `inputs`：`{<Input 节点名>: base64(float32 小端字节)}`，长度必须等于 `steps*prod(该节点 shape)`；
- `probes`：缺省 = 全部 Output 节点；`"*"` = 全部顶层节点；神经元节点尽量附膜电位 `v`、发放节点附 `spikes`；
- 响应附带 `notes`（str|null，说明该后端的离散方式与语义约束）；
- 所有后端在适配层统一按 NIR 语义对齐：请求步长 `dt` 生效、`tau` 秒→步数换算、`r`/`v_leak`/`v_reset` 按 NIR 生效、每步最多发 1 个脉冲、阈值比较严格大于、硬复位、膜电位以 NIR 原单位上报；表达不了的节点或参数在 `check` 里如实判不支持；
- `custom`（仅 `--allow-custom` 开启时接受）：`{<节点名>: python 源码}`，源码须定义 `make(node, dt) -> torch.nn.Module`，forward(x) 输出本步张量、状态自持（可选 `reset()`/`_spikevis_state_reset()`、`spikevis_get_v()`）。

## 后端与语义

- **reference**：纯 numpy 参照实现，语义按冻结约定（同仓库 JS 参考引擎对拍用同一条）：单步内拓扑序求值、多输入求和、回边读上一步输出；NIR 方程 `τ·v̇ = (v_leak − v) + R·I` 的精确解——LIF/LI `v ← v_leak + (v−v_leak)·a + R·x·(1−a)`（a = exp(−dt/τ)，输入项用 −expm1 计算），Cuba 双指数同理（i 与 v 的输入项各乘各自 的 (1−a)），I/IF 走 Euler `v ← v + R·x·dt`；发放严格大于阈值、硬复位；Delay 逐元素 `round(delay/dt)` 步环形缓冲；Conv `'same'` 总填充 = `dilation*(k-1)`、输出 `ceil(n/stride)`；池化填充按零计入平均；全程 float32（衰减与输入权重 float64 算完转 float32）。
- **norse / snntorch / sinabs / spikingjelly / rockpool**：在适配层用各框架自身的神经元类实现 NIR 语义对齐，按请求 `dt` 推进。`check` 逐节点验证框架是否可忠实表达该节点及参数；`run` 经共享执行器按拓扑序逐步推进（回边一步延迟、任意节点可探针）。
- **lava / lava-dl**：占位条目（无官方 NIR 导入入口或已归档），`check`/`run` 如实拒绝。

各后端在 NIR 语义对齐后，残留差异仅来自离散化方式（精确指数解 vs 显式欧拉）以及硬件/事件驱动后端的固有模型边界。`tests/test_cross_backend.py` 会把相对 reference 的最大偏差打印成表写入 `tests/output/cross_backend.md`。

## Python 扩展接口

```python
from spikevis_server.backends import register_backend, register_node_mapping
import nir

register_backend("my-backend", MyBackend())               # 注册自定义后端
register_node_mapping("norse", nir.Scale, my_factory)     # 覆盖某后端的节点映射
# my_factory(node, dt) -> torch.nn.Module（逐步调用，状态自持）
```

## 测试

```bash
cd server
.venv/bin/python -m pytest tests -x -q     # 全部用例（含真实进程启停）
```

- 契约测试用内存 ASGI 客户端（starlette 的 TestClient 需要 httpx，不在依赖组里，故用等价的最小驱动器）；
- 真实服务启停测试用随机空闲端口绑 127.0.0.1，按记录的 PID 关闭；
- reference 数值用例（LIF 手算、硬复位、严格大于、回边延迟、Delay 环形缓冲、池化零填充）各配阴性对照；
- 跨后端对比只断言有限值与形状一致，偏差如实落盘 `tests/output/`（不入库）。
