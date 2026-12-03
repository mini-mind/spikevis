# 组件说明

界面组件按功能模块分目录（editor/ sim/ nwb/ eeg/ home/），每模块一个对外入口
`index.js`——模块内部文件不对外，模块之间不互相 import（跨模块通信只经 `src/app`
的具名服务，依赖规则见 `docs/dev/README.md`）。本目录根只留壳组件
（AppTopBar/DocsDialog）与共享小件（perfLog）。route（'home' | 'editor' | 'nwb' | 'edf'）
在 `App.vue`（装配层），各线的页壳挂载、撤销/重做、全局快捷键、文件装载都从
`ROUTE_CONFIGS` 映射表（在 `src/app/composables/useViewRouter.js`）查表分派——
新增一条数据线不改这里的硬编码分支（接入方式见 `docs/dev/README.md` 架构总览）。

## 顶栏与主页（本目录根）

### AppTopBar.vue
全局顶栏：左区品牌按钮（动作电位 logo + Spike Vis，点击回主页）；右区 route 工具区
（`ROUTE_TOOLBARS` 映射表按当前 route 生成条目，编辑器线开头挂"由 ONNX 转换"来源徽标）
+ 齿轮配置菜单（打开文件 / 语言切换 / 文档，页面无关的通用动作收束于此）。有键位的
按钮 title 标注快捷键（展示面，与 `src/io/keymaps.js` 键位表一致）

### DocsDialog.vue
文档弹窗（六标签）：快速上手（含三线快捷键总表）/ EEG / NWB / NIR 编辑器 / ONNX 导入 /
关于与许可（品牌、版本、NIR 外链、h5wasm NIST 与 HDF5 许可声明——许可条款要求随页保留）。
打开时默认定位当前 route 对应标签

### perfLog.js
性能打点收集器工厂（`createPerfLog(line, initial)`），nwb/edf 两线各有单例，
window 机读句柄按线分槽

## 主页（home/ 子目录）

### home/HomeView.vue
主页：顶部品牌区（logo + 产品名 + 副标题）+ 工具区三张入口卡（NIR 编辑器 / EEG 标注 / 单元审阅，工具名 + 一两句说明 + 示例按钮；NIR 卡另有 ONNX 示例按钮；Docker 启动命令仅在页面未由仿真服务托管时显示）+ 底部一排展示用局部截图小图（CSS 取局部，不可点击、仅作展示）。

## 编辑器线（editor/ 子目录；App.vue 内嵌树，经 editor/index.js 入口装配）

### editor/NetworkCanvas.vue
网络画布：空白左键拖拽框选（带选框高亮）、中键/右键拖拽平移、右键单击打开应用菜单、
双击空白就地新建节点、滚轮缩放；节点/边的编辑动作统一 emit 给 App 分派

### editor/ModelSidebar.vue
模型侧边栏：节点详情、参数编辑与操作按钮；默认收起，点击节点后显示，取消选择后收起

### editor/SubgraphBar.vue
子图导航条：进入子图后显示层级面包屑与返回按钮，根层不显示

### editor/NewNodeDialog.vue / editor/PruneDialog.vue
新建节点、通道剪枝两个对话框

### editor/OnnxImportDialog.vue
ONNX 导入对话框：ReLU 映射选项（Threshold / LIF，LIF 参数可设）、支持与暂不支持算子的
范围展示（读 `src/core/onnx/map.js`）、转换失败内联展示；确认后 emit 给 App 走
`convertOnnxToNir` -> 编辑器既有装载管线

### editor/NodePalette.vue
左侧可折叠节点面板：按输入输出 / 神经元 / 突触 / 形状分组列出 18 种可新建节点，支持拖拽到画布落点新建（自定义 MIME 与外部文件拖入隔离）或点击在画布中心新建。

### editor/WeightHeatmap.vue
权重热图编辑组件（挂在 ModelSidebar 中）：对 Linear / Affine / Conv 权重用 canvas 自绘发散配色热图，点击格子可改单个权重，悬停滚轮 ±10%，大矩阵截取前 64×64 子块。

### editor/CompatDialog.vue / editor/SnippetDialog.vue
目标兼容性报告对话框（本机服务已连接且后端已安装时走 simulationService.check 实测，否则走 `checkTargetSupport` 静态表）与框架加载代码片段对话框（支持替换当前文件名与一键复制）。

## 仿真面板（sim/ 子目录）

### sim/SimPanel.vue / sim/ProbeView.vue / sim/BackendCompare.vue / sim/analysis.js
编辑器右侧停靠仿真面板：连接本机服务（经 simulationService）、配置步长/步数与刺激（含 NIRData 文件导入与"来自 NWB 放电"——经 stimulusService 生成，本模块不知道 NWB 的存在）、通过 Web Worker 运行本页参考引擎（带取消与主线程回落）、下载 NIRData / TSV 记录、导出 NWB（经 simulationService）、节点探针图（脉冲光栅 + 膜电位）与多后端偏差对比表。

## NWB 数据线（nwb/ 子目录）

### nwb/NwbView.vue
NWB 数据打标视图页壳：空态（打开入口 + 拖入高亮 + 支持的格式信息卡）与三栏布局、
顶部状态条、文件守卫（500 MB / 2000 单元）、打标动作与 phy 会话包导出；打开逻辑经
`openFile(file)` 暴露给 App 按路由调用

### nwb/UnitList.vue
单元列表（虚拟滚动行，标签色点与放电数；↑/↓ 键盘导航联动光栅）

### nwb/RasterView.vue
放电光栅（canvas 逐行绘制、时间窗、超 20 万点抽稀、Shift+←/→ 整窗翻页）

### nwb/LabelPanel.vue
标签侧栏：当前选中单元的标签按钮、计数、下一个未打标、导出入口（动作 emit 给页壳）

## EDF 数据线（eeg/ 子目录）

### eeg/EegView.vue
EEG 波形浏览与标注视图页壳（页壳契约对齐 NwbView）：空态（打开入口 + 拖入高亮 +
支持的格式信息卡）与"已打开"布局（状态条 / 控件行 / WaveView / EventPanel）、
文件守卫（1 GB / 512 路信号，EdfOpenError.code -> i18n 对应表）、会话生命周期
（KeepAlive 保活、换文件先 close 旧会话）、快捷键标注动作与标注 TSV 导出；
打开逻辑经 `openFile(file)` 暴露给 App 按路由调用

### eeg/WaveView.vue
多通道波形主视图（canvas 每通道一行堆叠，时间轨与事件轨固定在顶部）：
纯受控组件，视口状态在页壳；分窗取数、按像素列最小/最大抽稀、负向上极性翻转、
拖选时间段创建带时长标注事件

### eeg/EventPanel.vue
事件侧栏：顶部固定区（标题、导出标注 TSV 按钮、光标位置、按标签的用户事件计数）、
独立滚动的列表区（用户标注事件可点击跳转 + EDF+ 注释只读展示）、底部固定快捷键提示
（动作 emit 给页壳）
