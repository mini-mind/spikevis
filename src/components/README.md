# 组件说明

界面组件分两组：编辑器线的组件放在本目录根下，数据线的组件按线收在 `nwb/` 与 `eeg/` 子目录。
顶层 route（'editor' | 'nwb' | 'edf'）在 `App.vue`，各线的页壳挂载、撤销/重做、全局快捷键、
文件装载都从 `App.vue` 的 `ROUTE_CONFIGS` 映射表查表分派——新增一条数据线不改这里
的硬编码分支（接入方式见 `docs/DEVELOPMENT.md` 架构总览）。

## 编辑器线（App.vue 内嵌树，本目录根）

### NetworkCanvas.vue
网络画布组件，负责显示网络图和拖拽提示
- 当没有模型时显示拖拽提示区域
- 当有模型时显示网络图（节点/边/多选/框选/连线模式）
- 处理节点选择、取消选择与右键编辑动作，编辑动作统一 emit 给 App 分派

### ModelSidebar.vue
模型侧边栏组件，包含节点详情、参数编辑与操作按钮
- 默认收起状态（右侧隐藏），点击节点后显示，取消选择后自动收起

### SubgraphBar.vue
子图导航条：进入子图后显示层级面包屑与返回按钮，根层不显示

### FunctionMenu.vue
左上角功能菜单。通用条目（打开文件/语言/帮助/关于）固定，线段条目按
`ROUTE_MENUS`（route -> 条目配置表）生成，切换视图统一走 `switch-route` 事件

### HelpDialog.vue
帮助弹窗，所有 route 共用；每条线的帮助段按 `ROUTE_HELP_SECTIONS`
（route -> 段配置表）显示，通用段固定

### OnnxImportDialog.vue
ONNX 导入对话框（编辑器线）：ReLU 映射选项（Threshold / LIF，LIF 参数可设）、
支持与暂不支持算子的范围展示（读 `src/core/onnx/map.js`）、转换失败内联展示；
确认后 emit 给 App 走 `convertOnnxToNir` -> 编辑器既有装载管线

### AboutDialog.vue / NewNodeDialog.vue / PruneDialog.vue
关于（含 h5wasm/HDF5 许可声明）、新建节点、通道剪枝三个对话框

## NWB 数据线（nwb/ 子目录）

### nwb/NwbView.vue
NWB 数据打标视图页壳：空态（打开入口 + 拖入高亮 + 支持的格式信息卡）与三栏布局、
顶部状态条、文件守卫（500 MB / 2000 单元）、打标动作与 phy 会话包导出；打开逻辑经
`openFile(file)` 暴露给 App 按路由调用

### nwb/UnitList.vue
单元列表（虚拟滚动行，标签色点与放电数）

### nwb/RasterView.vue
放电光栅（canvas 逐行绘制、时间窗、超 20 万点抽稀）

### nwb/LabelPanel.vue
标签侧栏：当前选中单元的标签按钮、计数、下一个未打标、导出入口（动作 emit 给页壳）

### nwb/perfLog.js
性能打点收集器（预注册 §3 的 A1/B1/C1/C2 口径）

## EDF 数据线（eeg/ 子目录）

### eeg/EegView.vue
EEG 波形浏览与标注视图页壳（页壳契约对齐 NwbView）：空态（打开入口 + 拖入高亮 +
支持的格式信息卡）与"已打开"布局（状态条 / 控件行 / WaveView / EventPanel）、
文件守卫（1 GB / 512 路信号，EdfOpenError.code -> i18n 对应表）、会话生命周期
（KeepAlive 保活、换文件先 close 旧会话）、快捷键标注动作与标注 TSV 导出；
打开逻辑经 `openFile(file)` 暴露给 App 按路由调用

### eeg/WaveView.vue
多通道波形主视图（canvas 每通道一行堆叠，时间轨与事件轨固定在顶部）：
纯受控组件，视口状态在页壳；分窗取数、按像素列最小/最大抽稀、负向上极性翻转

### eeg/EventPanel.vue
事件侧栏：顶部固定区（标题、导出标注 TSV 按钮、光标位置、按标签的用户事件计数）、
独立滚动的列表区（用户标注事件可点击跳转 + EDF+ 注释只读展示）、底部固定快捷键提示
（动作 emit 给页壳）

### eeg/perfLog.js
性能打点收集器（EDF 线口径：openMs / eventMs / firstFrameMs / windowSwitchMs）
