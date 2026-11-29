# 组件说明

界面组件分三组：编辑器线的组件放在本目录根下，数据线的组件按线收在 `nwb/` 与 `eeg/` 子目录，
主页在 `home/`。route（'home' | 'editor' | 'nwb' | 'edf'）在 `App.vue`，各线的页壳挂载、
撤销/重做、全局快捷键、文件装载都从 `App.vue` 的 `ROUTE_CONFIGS` 映射表查表分派——
新增一条数据线不改这里的硬编码分支（接入方式见 `docs/DEVELOPMENT.md` 架构总览）。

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
主页：上部品牌区（logo + 产品名 + 副标题）+ 四张格式卡片（EEG / NWB / NIR / ONNX，
真实视图截图作背景带），每卡片"试试示例"按钮 fetch `public/samples/` 内置样例后
走 App 统一文件路由（与拖入文件同管线）；底部一行规划中格式

## 编辑器线（App.vue 内嵌树，本目录根）

### NetworkCanvas.vue
网络画布：空白左键拖拽框选（带选框高亮）、中键/右键拖拽平移、右键单击打开应用菜单、
双击空白就地新建节点、滚轮缩放；节点/边的编辑动作统一 emit 给 App 分派

### ModelSidebar.vue
模型侧边栏：节点详情、参数编辑与操作按钮；默认收起，点击节点后显示，取消选择后收起

### SubgraphBar.vue
子图导航条：进入子图后显示层级面包屑与返回按钮，根层不显示

### NewNodeDialog.vue / PruneDialog.vue
新建节点、通道剪枝两个对话框

### OnnxImportDialog.vue
ONNX 导入对话框：ReLU 映射选项（Threshold / LIF，LIF 参数可设）、支持与暂不支持算子的
范围展示（读 `src/core/onnx/map.js`）、转换失败内联展示；确认后 emit 给 App 走
`convertOnnxToNir` -> 编辑器既有装载管线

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
