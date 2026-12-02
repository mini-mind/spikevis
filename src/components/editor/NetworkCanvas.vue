<template>
  <div class="network-canvas" @click="closeContextMenu">
    <!-- 拖拽提示区域（drop 交给 App 层窗口级统一路由，这里只做拖入高亮） -->
    <div v-if="!hasModel" class="drop-zone" @dragover="handleDragOver" @dragleave="handleDragLeave">
      <div class="drop-content">
        <div class="logo">
          <span class="logo-text">Spike</span>
          <!-- 品牌 logo：动作电位波形（与 public/logo.svg 同款，内联以便 currentColor 联动主题） -->
          <div class="logo-icon">
            <svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
              <path d="M 2 14 H 8 L 11.5 4 L 14 17 L 16.5 14 H 22" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
          </div>
          <span class="logo-text">Vis</span>
        </div>
        <!-- 打开按钮：原始 File 交 App.openFileAuto 按类型路由（编辑器空态也能直接开 NWB） -->
        <button class="open-button" @click="$emit('requestOpen')">
          {{ t('canvas.openModel') }}
        </button>
      </div>
    </div>

    <!-- 网络图区域：外层包裹层承接尺寸与拖放事件；vis-network 的容器单独一层，
         框选线框放在它的外面——画布引擎重绘时会接管并重建容器内的子节点，
         Vue 条件渲染的元素若挂在同一个容器里，生产构建下插入节点时锚点已被
         引擎清掉，会抛 insertBefore 空引用 -->
    <div
      v-else
      class="network-wrap"
      @dragover="handlePaletteDragOver"
      @drop="handlePaletteDrop"
    >
      <div ref="networkContainer" class="network-container"></div>
      <!-- 框选线框：必须走模板渲染（scoped 样式对 createElement 动态节点不生效） -->
      <div v-if="boxRect" class="sv-box-select" :style="boxRectStyle"></div>
    </div>

    <!-- 连线模式横幅 -->
    <div v-if="hasModel && connectMode" class="connect-banner">
      <span v-if="!connectSource">{{ t('canvas.connectPick') }}</span>
      <span v-else>{{ t('canvas.connectFrom', { src: connectSource }) }}</span>
      <button class="banner-button" @click.stop="cancelConnect">{{ t('canvas.exitConnect') }}</button>
    </div>

    <!-- 右键菜单 -->
    <div
      v-if="contextMenu.visible"
      class="context-menu"
      :style="{ left: contextMenu.x + 'px', top: contextMenu.y + 'px' }"
      @click.stop
    >
      <template v-if="contextMenu.targetType === 'node'">
        <div
          v-if="targetPrunable"
          class="context-item"
          @click="emitAction({ kind: 'request-prune', name: contextMenu.targetId })"
        >{{ t('canvas.ctxPrune') }}</div>
        <div class="context-item" @click="startConnectFrom(contextMenu.targetId)">{{ t('canvas.ctxConnectFrom') }}</div>
        <div class="context-item" @click="emitAction({ kind: 'request-rename', name: contextMenu.targetId })">{{ t('canvas.ctxRename') }}</div>
        <div
          v-if="selectedIds.length >= 2 && selectedIds.includes(contextMenu.targetId)"
          class="context-item"
          @click="emitAction({ kind: 'request-group', names: [...selectedIds] })"
        >{{ t('canvas.ctxGroup', { n: selectedIds.length }) }}</div>
        <div
          v-if="targetNodeType === 'NIRGraph'"
          class="context-item"
          @click="emitAction({ kind: 'request-enter', name: contextMenu.targetId })"
        >{{ t('subgraph.enter') }}</div>
        <div
          v-if="targetNodeType === 'NIRGraph'"
          class="context-item"
          @click="emitAction({ kind: 'request-ungroup', name: contextMenu.targetId })"
        >{{ t('canvas.ctxUngroup') }}</div>
        <div class="context-item danger" @click="emitAction({ kind: 'request-remove', name: contextMenu.targetId })">{{ t('canvas.ctxRemove') }}</div>
      </template>
      <template v-else-if="contextMenu.targetType === 'edge'">
        <div class="context-item danger" @click="emitAction({ kind: 'request-disconnect', src: contextMenu.targetId[0], dst: contextMenu.targetId[1] })">{{ t('canvas.ctxDisconnect') }}</div>
      </template>
      <template v-else>
        <div class="context-item" @click="emitAction({ kind: 'request-add-node-at', x: contextMenu.canvasX, y: contextMenu.canvasY })">{{ t('canvas.ctxAddNode') }}</div>
      </template>
    </div>
  </div>
</template>

<script>
import { ref, computed, markRaw, onMounted, onUnmounted, nextTick, watch } from 'vue'
import { Network } from 'vis-network'
import { DataSet } from 'vis-data'
import { t } from '../../i18n/index.js'
import { rateColor, format3Sig } from '../../io/simFormat.js'
import { PALETTE_DRAG_MIME } from './NodePalette.vue'

export default {
  name: 'NetworkCanvas',
  props: {
    modelData: {
      type: Object,
      default: null
    },
    hasModel: {
      type: Boolean,
      default: false
    },
    // 被改动的节点名清单(画布上橙色边框标记)
    changedNames: {
      type: Array,
      default: () => []
    },
    // 有问题的节点名清单(画布上红色标记)
    issueNodes: {
      type: Array,
      default: () => []
    },
    // 有问题的边 ['a->b', ...](画布上红色)
    issueEdges: {
      type: Array,
      default: () => []
    },
    // 连线模式开关(工具栏切换)
    connectMode: {
      type: Boolean,
      default: false
    },
    // 会话序号:载入新文件时 +1,画布据此整体重排;普通编辑不换序号,
    // 走差量更新保持没动的节点位置不变(坐标存会话状态,不写进 NIR 文件)
    sessionKey: {
      type: Number,
      default: 0
    },
    // 进入子图的视图路径字符串(如 'block' 或 'block/inner');变化 = 换层,
    // 画布整体重排(每层是不同的图),位置存储也按层分开记
    viewKey: {
      type: String,
      default: ''
    },
    // 仿真发放率 { [节点名]: 0–1 }(有值时节点边框按发放率冷热着色;
    // 键是当前层的局部名,App 已按子图层做好映射)
    simRates: {
      type: Object,
      default: null
    },
    // 仿真相对偏差 { [节点名]: 偏差 }(超阈值时节点加红色虚线框并在 title 写偏差;
    // 键是当前层的局部名)
    simDiff: {
      type: Object,
      default: null
    },
    // 偏差阈值(与对比表共用同一状态,默认 1e-3)
    simDiffThreshold: {
      type: Number,
      default: 1e-3
    },
    // 左右浮层占位（用于视图居中与缩放计算，让图落在左右栏之间的可视画布中央）
    viewportInset: {
      type: Object,
      default: () => ({ left: 44, right: 38 })
    }
  },
  emits: ['nodeSelect', 'nodeDeselect', 'selectionChange', 'requestOpen', 'action'],
  setup(props, { emit }) {
    const networkContainer = ref(null)
    const network = ref(null)
    const nodes = ref(new DataSet())
    const edges = ref(new DataSet())
    // 连线模式内部状态:当前已选的起点节点
    const connectSource = ref('')
    // 右键菜单状态（含画布坐标，便于右键空白“添加节点”精准落点）
    const contextMenu = ref({ visible: false, x: 0, y: 0, canvasX: 0, canvasY: 0, targetType: 'blank', targetId: null })
    // 多选:当前选中的节点 id 清单(Ctrl+点选;成组菜单用)
    const selectedIds = ref([])
    // 布局会话状态:节点 id -> {x, y};只在内存里,不写进 NIR 文件
    const positionStore = new Map()
    // 初始层级布局稳定后冻结物理引擎,之后的编辑不再整体重排
    const physicsFrozen = ref(false)
    let lastSessionKey = null
    // 上一次的视图层键(进入子图/返回上层时画布整体重排)
    let lastViewKey = null

    // 主题取色:颜色只在 src/styles/theme.css 一处定义,脚本用变量名现读。
    // documentElement 在模块执行前已存在,:root 变量随时可读。
    const cssVar = (name) => {
      const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim()
      return v || '#808080'
    }
    // 缓存一轮:画布初始化和每次数据刷新都会取色,避免重复触发样式计算
    const themeColors = {}
    const themeColor = (name) => {
      if (!(name in themeColors)) themeColors[name] = cssVar(name)
      return themeColors[name]
    }
    // 读无单位数值变量(如 --sv-min-scale: 0.75),解析失败回退 fallback
    const numVar = (name, fallback) => {
      const v = Number.parseFloat(cssVar(name))
      return Number.isFinite(v) ? v : fallback
    }

    // 节点类别:标题行颜色按类别区分(输入输出/神经元/突触权重/池化形状/子图)
    const CATEGORY_OF = {
      Input: 'io', Output: 'io',
      LIF: 'neuron', LI: 'neuron', IF: 'neuron', I: 'neuron', CubaLIF: 'neuron', CubaLI: 'neuron',
      Linear: 'synapse', Affine: 'synapse', Conv1d: 'synapse', Conv2d: 'synapse',
      SumPool2d: 'shape', AvgPool2d: 'shape', Flatten: 'shape', Scale: 'shape', Threshold: 'shape', Delay: 'shape',
      NIRGraph: 'graph'
    }
    const CATEGORY_VAR = {
      io: '--sv-cat-io',
      neuron: '--sv-cat-neuron',
      synapse: '--sv-cat-synapse',
      shape: '--sv-cat-shape',
      graph: '--sv-cat-graph',
      other: '--sv-cat-other'
    }

    // 把 #rrggbb 转为带透明度的 rgba（用于节点标题条着色与类别连线）
    const hexToRgba = (hex, alpha) => {
      const m = /^#?([0-9a-f]{6})$/i.exec(String(hex || '').trim())
      if (!m) return `rgba(130, 130, 130, ${alpha})`
      const v = parseInt(m[1], 16)
      return `rgba(${(v >> 16) & 255}, ${(v >> 8) & 255}, ${v & 255}, ${alpha})`
    }

    // 圆角矩形路径辅助（兼容所有浏览器版本）
    const roundRectPath = (ctx, x, y, w, h, r) => {
      const rad = Math.min(r, w / 2, h / 2)
      ctx.beginPath()
      ctx.moveTo(x + rad, y)
      ctx.lineTo(x + w - rad, y)
      ctx.quadraticCurveTo(x + w, y, x + w, y + rad)
      ctx.lineTo(x + w, y + h - rad)
      ctx.quadraticCurveTo(x + w, y + h, x + w - rad, y + h)
      ctx.lineTo(x + rad, y + h)
      ctx.quadraticCurveTo(x, y + h, x, y + h - rad)
      ctx.lineTo(x, y + rad)
      ctx.quadraticCurveTo(x, y, x + rad, y)
      ctx.closePath()
    }

    // 按像素宽度截断文本（加省略号），保证节点名不超出圆角卡片
    const fitText = (ctx, text, maxWidth) => {
      const s = String(text || '')
      if (ctx.measureText(s).width <= maxWidth) return s
      let end = s.length
      while (end > 1 && ctx.measureText(`${s.slice(0, end)}…`).width > maxWidth) {
        end -= 1
      }
      return `${s.slice(0, end)}…`
    }

    // ComfyUI 风格圆角节点卡绘制（挂在 vis-network afterDrawing）：
    // 底层 shape:'box' 保持精确矩形碰撞盒、连线落点、框选与布局，
    // 这里直接按每个节点的精确包围盒绘制类别色标题条、卡面、端口小圆点与状态边框。
    const drawComfyNodes = (ctx) => {
      if (!network.value || !network.value.body || !network.value.body.nodes) return
      const bodyNodes = network.value.body.nodes
      const fontFamily = themeColor('--sv-font')
      const monoFamily = themeColor('--sv-font-mono')
      const bgCanvas = themeColor('--sv-bg-canvas')
      const allItems = nodes.value.get()

      for (const item of allItems) {
        const body = bodyNodes[item.id]
        if (!body || !body.shape) continue
        const { left, top, width, height } = body.shape
        if (!Number.isFinite(left) || !Number.isFinite(top) || !width || !height) continue

        const card = item._card || {}
        const catColor = card.catColor || themeColor('--sv-cat-other')
        const selected = !!body.selected
        const hover = !!body.hover
        const isIssue = !!card.isIssue
        const isChanged = !!card.isChanged
        const simOver = !!card.simOver
        const simRate = card.simRate
        const rateCol = card.rateCol || ''
        const radius = 10
        const headerH = 28

        ctx.save()

        // 1. 卡片阴影与主体底色
        ctx.shadowColor = selected ? 'rgba(49, 185, 244, 0.28)' : 'rgba(0, 0, 0, 0.45)'
        ctx.shadowBlur = selected ? 16 : 10
        ctx.shadowOffsetX = 0
        ctx.shadowOffsetY = selected ? 2 : 4
        roundRectPath(ctx, left, top, width, height, radius)
        ctx.fillStyle = isIssue
          ? themeColor('--sv-bg-node-issue')
          : (selected ? '#2b2d34' : (hover ? '#282a30' : '#222327'))
        ctx.fill()

        // 清除阴影，绘制裁剪内容
        ctx.shadowColor = 'transparent'
        ctx.shadowBlur = 0
        ctx.shadowOffsetX = 0
        ctx.shadowOffsetY = 0

        // 2. 顶部类别色标题条（裁剪在圆角卡片内）
        ctx.save()
        roundRectPath(ctx, left, top, width, height, radius)
        ctx.clip()

        ctx.fillStyle = '#1b1c20'
        ctx.fillRect(left, top, width, headerH)
        ctx.fillStyle = hexToRgba(catColor, 0.22)
        ctx.fillRect(left, top, width, headerH)
        // 顶缘 3px 高饱和类别色条
        ctx.fillStyle = catColor
        ctx.fillRect(left, top, width, 3)
        // 标题条底部分隔细线
        ctx.fillStyle = 'rgba(255, 255, 255, 0.08)'
        ctx.fillRect(left, top + headerH - 1, width, 1)

        // 标题条左侧类别圆点 + 节点类型名
        ctx.beginPath()
        ctx.arc(left + 13, top + 15.5, 4, 0, Math.PI * 2)
        ctx.fillStyle = catColor
        ctx.fill()

        ctx.font = `700 13px ${fontFamily}`
        ctx.fillStyle = '#f3f5f8'
        ctx.textAlign = 'left'
        ctx.textBaseline = 'middle'
        ctx.fillText(fitText(ctx, item.type || '', width - 34), left + 23, top + 15.5)

        // 3. 卡面正文：节点名 + 形状小字（+ 可选仿真发放率徽标）
        const bodyTop = top + headerH
        const bodyH = Math.max(36, height - headerH)
        const nameY = bodyTop + (card.meta ? bodyH * 0.34 : bodyH * 0.5)
        ctx.font = `600 14px ${fontFamily}`
        ctx.fillStyle = '#e6e8ed'
        ctx.fillText(fitText(ctx, item.id, width - 26), left + 13, nameY)

        if (card.meta) {
          const metaY = bodyTop + bodyH * 0.72
          ctx.font = `400 12px ${monoFamily}`
          ctx.fillStyle = '#9aa0aa'
          const maxMetaW = simRate !== undefined ? width - 74 : width - 26
          ctx.fillText(fitText(ctx, card.meta, Math.max(40, maxMetaW)), left + 13, metaY)
        }

        if (simRate !== undefined) {
          const badgeText = format3Sig(simRate)
          ctx.font = `600 11px ${monoFamily}`
          const tw = ctx.measureText(badgeText).width
          const bw = tw + 12
          const bh = 18
          const bx = left + width - bw - 10
          const by = top + height - bh - 8
          roundRectPath(ctx, bx, by, bw, bh, 5)
          ctx.fillStyle = 'rgba(0, 0, 0, 0.38)'
          ctx.fill()
          ctx.strokeStyle = rateCol || catColor
          ctx.lineWidth = 1
          ctx.stroke()
          ctx.fillStyle = '#f3f5f8'
          ctx.textAlign = 'center'
          ctx.fillText(badgeText, bx + bw / 2, by + bh / 2 + 0.5)
          ctx.textAlign = 'left'
        }

        ctx.restore()

        // 4. 节点卡描边（优先级：校验问题 > 偏差虚线 > 选中高亮 > 已修改 > 发放率 > 悬停 > 默认）
        let borderColor = '#3f414a'
        let borderWidth = 1.4
        let borderDashed = false
        if (hover) {
          borderColor = '#8f95a3'
          borderWidth = 1.8
        }
        if (simRate !== undefined && rateCol) {
          borderColor = rateCol
          borderWidth = 2.2
        }
        if (isChanged) {
          borderColor = themeColor('--sv-node-border-changed')
          borderWidth = 2.4
        }
        if (selected) {
          borderColor = themeColor('--sv-primary-hover')
          borderWidth = 2.4
        }
        if (simOver && !isIssue) {
          borderColor = themeColor('--sv-node-border-issue')
          borderWidth = 2.5
          borderDashed = true
        }
        if (isIssue) {
          borderColor = themeColor('--sv-node-border-issue')
          borderWidth = 2.8
          borderDashed = false
        }

        if (selected) {
          roundRectPath(ctx, left, top, width, height, radius)
          ctx.strokeStyle = 'rgba(49, 185, 244, 0.24)'
          ctx.lineWidth = 5.5
          ctx.stroke()
        }

        roundRectPath(ctx, left, top, width, height, radius)
        ctx.strokeStyle = borderColor
        ctx.lineWidth = borderWidth
        if (borderDashed) ctx.setLineDash([6, 4])
        ctx.stroke()
        if (borderDashed) ctx.setLineDash([])

        // 5. 左右端口小圆点（Input 无入端口，Output 无出端口）
        const portY = top + height / 2
        if (item.type !== 'Input') {
          ctx.beginPath()
          ctx.arc(left, portY, 5, 0, Math.PI * 2)
          ctx.fillStyle = '#2c2e36'
          ctx.fill()
          ctx.lineWidth = 2
          ctx.strokeStyle = bgCanvas
          ctx.stroke()
          ctx.beginPath()
          ctx.arc(left, portY, 3.2, 0, Math.PI * 2)
          ctx.fillStyle = selected ? themeColor('--sv-primary-hover') : '#9aa0aa'
          ctx.fill()
        }
        if (item.type !== 'Output') {
          ctx.beginPath()
          ctx.arc(left + width, portY, 5.2, 0, Math.PI * 2)
          ctx.fillStyle = catColor
          ctx.fill()
          ctx.lineWidth = 2
          ctx.strokeStyle = bgCanvas
          ctx.stroke()
        }

        ctx.restore()
      }
    }

    // vis-network 的画布选项:颜色全部来自主题变量；节点底层 box 设为透明碰撞盒，
    // 外观由 drawComfyNodes 精细绘制（标题条 + 端口圆点），连线按类别着色并走平滑贝塞尔曲线
    const buildNetworkOptions = () => {
      const edgeColor = themeColor('--sv-edge')
      const px = (name, fallback) => Number(cssVar(name)) || fallback
      const transparent = 'rgba(0, 0, 0, 0)'
      return {
        nodes: {
          shape: 'box',
          shapeProperties: { borderRadius: 10 },
          margin: { top: 14, bottom: 14, left: 16, right: 16 },
          widthConstraint: { minimum: Math.max(186, px('--sv-node-min-width', 186)) },
          heightConstraint: { minimum: Math.max(88, px('--sv-node-min-height', 88)) },
          font: { size: px('--sv-node-font-name', 15), face: themeColor('--sv-font'), color: transparent },
          borderWidth: 1,
          borderWidthSelected: 1,
          shadow: { enabled: false },
          color: {
            border: transparent,
            background: transparent,
            highlight: { border: transparent, background: transparent },
            hover: { border: transparent, background: transparent }
          }
        },
        edges: {
          width: 2.2,
          selectionWidth: 1.8,
          hoverWidth: 1.2,
          color: { color: edgeColor, highlight: '#ffffff', hover: themeColor('--sv-primary-hover') },
          smooth: { type: 'cubicBezier', forceDirection: 'horizontal', roundness: 0.45 },
          arrows: { to: { enabled: true, scaleFactor: 0.45 } }
        },
        physics: {
          enabled: true,
          hierarchicalRepulsion: { nodeDistance: 280, springLength: 320 },
          solver: 'hierarchicalRepulsion'
        },
        layout: {
          hierarchical: {
            enabled: true,
            direction: 'LR',
            sortMethod: 'directed',
            levelSeparation: 320,
            nodeSpacing: 150
          }
        },
        interaction: { hover: true, tooltipDelay: 200, multiselect: true }
      }
    }
    const networkOptions = buildNetworkOptions()

    // 会话位置键:按"视图层 + 节点名"分开记,根层与各子图层的同名节点互不串位
    const posKey = (id) => (props.viewKey ? `${props.viewKey}\u0001${id}` : id)

    // 把当前画布坐标抄进会话存储(编辑差量更新后调用,供撤销/重做恢复位置)
    const capturePositions = () => {
      if (!network.value) return
      const pos = network.value.getPositions()
      for (const id of Object.keys(pos)) {
        positionStore.set(posKey(id), { x: pos[id].x, y: pos[id].y })
      }
    }

    // 重叠检测与修正:两两比较节点包围盒,横向重叠时把右侧节点推开到
    // 最小间距(LR 布局的主轴是 x,只调 x 不动 y;同层的节点纵向错开不受影响)。
    // 兜底用:正常情况下层级布局 + levelSeparation 已保证间距,任何意外路径
    // (物理过早收敛、节点尺寸变化等)造成的重叠都在这里被推开。
    const resolveOverlaps = () => {
      if (!network.value) return false
      const pos = network.value.getPositions()
      const boxes = []
      for (const id of Object.keys(pos)) {
        const body = network.value.body && network.value.body.nodes ? network.value.body.nodes[id] : null
        boxes.push({
          id,
          x: pos[id].x,
          y: pos[id].y,
          w: (body && body.shape && body.shape.width) || (body && body.width) || 220,
          h: (body && body.shape && body.shape.height) || (body && body.height) || 96
        })
      }
      if (boxes.length < 2) return false
      boxes.sort((a, b) => a.x - b.x)
      // 卡片宽约 215px，留出约 96px 的清晰连线弧长（ComfyUI 视觉节奏）
      const GAP = 96
      let moved = false
      for (let i = 1; i < boxes.length; i++) {
        const prev = boxes[i - 1]
        const cur = boxes[i]
        // 纵向不相交的盒子(同层错开)不需要横向间隔
        const yOverlap = Math.abs(prev.y - cur.y) < (prev.h + cur.h) / 2 + 28
        if (!yOverlap) continue
        const minDx = (prev.w + cur.w) / 2 + GAP
        if (cur.x - prev.x < minDx) {
          cur.x = prev.x + minDx
          moved = true
        }
      }
      if (moved) {
        for (const b of boxes) network.value.moveNode(b.id, b.x, b.y)
      }
      return moved
    }

    // 初始布局稳定后:关物理引擎与层级布局,后续编辑不再整体重排;
    // 先推开可能存在的重叠,再适配视图(带最小缩放下限),让载入后的图自动填满画布。
    // 注意两步 setOptions 的顺序:vis-network 关层级布局时会把"开层级时备份的
    // 物理选项"恢复回来(adaptAllOptionsForHierarchicalLayout 的 optionsBackup
    // 机制;顶层 setOptions 里布局模块先于物理模块执行),同一次调用里传
    // physics:{enabled:false} 会被备份恢复又打开(实测:物理一直没关掉,
    // 粘贴/双击新建触发重模拟,整图漂移)。先关布局、再用布尔直通关物理。
    const freezeLayout = () => {
      if (!network.value || physicsFrozen.value) return
      physicsFrozen.value = true
      network.value.setOptions({ layout: { hierarchical: { enabled: false } } })
      network.value.setOptions({ physics: false })
      resolveOverlaps()
      fitWithMinScale()
      capturePositions()
    }

    // 按左右浮层占位把全部节点放进“当前可见区域”（画布宽减去左右浮层占位并留边距）：
    // 先调用 network.fit() 保证内部视口就绪，再按精确包围盒与可视区域算缩放和中心点。
    const fitToVisibleArea = () => {
      if (!network.value || !networkContainer.value) return
      const ids = nodes.value.getIds()
      if (ids.length === 0) return
      const rect = networkContainer.value.getBoundingClientRect()
      if (rect.width < 10 || rect.height < 10) return
      const leftPad = Math.max(0, Number(props.viewportInset && props.viewportInset.left) || 0) + 40
      const rightPad = Math.max(0, Number(props.viewportInset && props.viewportInset.right) || 0) + 40
      const topPad = 48
      const bottomPad = 56
      const availW = Math.max(200, rect.width - leftPad - rightPad)
      const availH = Math.max(160, rect.height - topPad - bottomPad)

      let minX = Infinity
      let maxX = -Infinity
      let minY = Infinity
      let maxY = -Infinity
      const pos = network.value.getPositions(ids)
      for (const id of ids) {
        const p = pos[id]
        if (!p) continue
        const body = network.value.body && network.value.body.nodes ? network.value.body.nodes[id] : null
        // 额外加 16px 计入左右端口圆点与选中描边光晕
        const w = ((body && body.shape && body.shape.width) || (body && body.width) || 220) + 16
        const h = ((body && body.shape && body.shape.height) || (body && body.height) || 96) + 12
        minX = Math.min(minX, p.x - w / 2)
        maxX = Math.max(maxX, p.x + w / 2)
        minY = Math.min(minY, p.y - h / 2)
        maxY = Math.max(maxY, p.y + h / 2)
      }
      if (!Number.isFinite(minX)) {
        network.value.fit({ animation: false })
        return
      }
      const graphW = Math.max(1, maxX - minX)
      const graphH = Math.max(1, maxY - minY)
      const scale = Math.max(0.2, Math.min(availW / graphW, availH / graphH, 1.05))
      const graphCenterX = (minX + maxX) / 2
      const graphCenterY = (minY + maxY) / 2
      // 可视区域中心相对整块画布容器中心的像素偏移
      const visibleCenterDomX = leftPad + availW / 2
      const visibleCenterDomY = topPad + availH / 2
      const domShiftX = rect.width / 2 - visibleCenterDomX
      const domShiftY = rect.height / 2 - visibleCenterDomY
      network.value.fit({ animation: false })
      network.value.moveTo({
        position: {
          x: graphCenterX + domShiftX / scale,
          y: graphCenterY + domShiftY / scale,
        },
        scale,
        animation: false,
      })
    }

    const fitWithMinScale = () => {
      fitToVisibleArea()
    }

    // ---------- 选择同步与多选增强 ----------
    // 选择状态变化(select/deselect 都会带出完整清单;多选靠 interaction.multiselect)
    // 提升到 setup 作用域:框选/范围选等程序化选中后也要走同一份同步
    const syncSelection = () => {
      if (!network.value) return
      const ids = network.value.getSelectedNodes()
      selectedIds.value = ids
      emit('selectionChange', ids)
      if (ids.length === 1) {
        // Shift+点击的 tap 也会走到这里:按下时带 Shift 的选中不做范围选锚点
        if (!downHadShift) rangeAnchorId = ids[0]
        emit('nodeSelect', nodes.value.get(ids[0]))
      } else {
        emit('nodeDeselect')
      }
    }

    // Shift+点击范围选的锚点(最近一次不带 Shift 的单选节点)
    let rangeAnchorId = null
    // pointerdown 时 Shift 是否按下:tap 先于 DOM click 触发,锚点判定要用按下瞬间的状态
    let downHadShift = false
    // 上次 pointerdown 的屏幕坐标:区分"点击"与"拖拽"(位移小于阈值才算点击)
    let lastDownPoint = null
    // 空白拖拽框选 / 中键平移的会话状态(框选拦截在捕获阶段,vis 的空白拖拽默认是平移)
    let boxState = null
    // 框选线框几何(响应式,走模板渲染——scoped 样式对 createElement 节点不生效)
    const boxRect = ref(null)
    const boxRectStyle = computed(() => boxRect.value
      ? { left: boxRect.value.left + 'px', top: boxRect.value.top + 'px', width: boxRect.value.width + 'px', height: boxRect.value.height + 'px' }
      : {})
    // 右键拖平移的会话状态与 contextmenu 抑制(拖动全程 + 松手后短窗内,原生右键菜单
    // 一律压掉;抑制挂在 window 捕获层——拖动出画布范围松手时事件不经过容器,容器级
    // 监听拦不住浏览器自带菜单)
    let rightPanState = null
    let rightPanDragging = false
    let suppressContextMenuUntil = 0
    let boundPointerEl = null

    // 画布内坐标(与 vis 的 pointer.DOM 同一坐标系):容器相对坐标 + hit test
    const hitAt = (clientX, clientY) => {
      const rect = networkContainer.value.getBoundingClientRect()
      const p = { x: clientX - rect.left, y: clientY - rect.top }
      const nodeId = network.value.getNodeAt(p)
      const edgeId = nodeId !== undefined ? undefined : network.value.getEdgeAt(p)
      return { p, nodeId, edgeId }
    }

    // 空白处按下左键:自己画选框(替换 vis 的默认平移);additive = Ctrl/Cmd 按住时在原选中上累加。
    // 位移极小的抬起按"点空白"处理,补上 vis tap 里的清除选中。
    // 线框用响应式 boxRect 走模板渲染——createElement 动态节点不带 scoped 属性,样式永远不会命中。
    const startBoxSelect = (start, additive) => {
      boxState = { additive: !!additive, startX: start.x, startY: start.y, endX: start.x, endY: start.y }
      boxRect.value = { left: start.x, top: start.y, width: 0, height: 0 }
      const onMove = (ev) => {
        if (!boxState) return
        const rect = networkContainer.value.getBoundingClientRect()
        boxState.endX = ev.clientX - rect.left
        boxState.endY = ev.clientY - rect.top
        boxRect.value = {
          left: Math.min(boxState.startX, boxState.endX),
          top: Math.min(boxState.startY, boxState.endY),
          width: Math.abs(boxState.endX - boxState.startX),
          height: Math.abs(boxState.endY - boxState.startY),
        }
      }
      const onUp = () => {
        window.removeEventListener('pointermove', onMove)
        window.removeEventListener('pointerup', onUp)
        const state = boxState
        boxState = null
        boxRect.value = null
        if (!state || !network.value) return
        if (Math.abs(state.endX - state.startX) < 4 && Math.abs(state.endY - state.startY) < 4) {
          // 位移极小 = 空白处单击:清空选中
          network.value.unselectAll()
          syncSelection()
          return
        }
        // 节点中心落在框内即选中
        const pos = network.value.getPositions()
        const x1 = Math.min(state.startX, state.endX)
        const x2 = Math.max(state.startX, state.endX)
        const y1 = Math.min(state.startY, state.endY)
        const y2 = Math.max(state.startY, state.endY)
        const picked = []
        for (const id of Object.keys(pos)) {
          const domPos = network.value.canvasToDOM(pos[id])
          if (domPos.x >= x1 && domPos.x <= x2 && domPos.y >= y1 && domPos.y <= y2) picked.push(id)
        }
        let finalIds = picked
        if (state.additive) {
          const set = new Set(network.value.getSelectedNodes())
          for (const id of picked) set.add(id)
          finalIds = [...set]
        }
        network.value.selectNodes(finalIds, false)
        syncSelection()
      }
      window.addEventListener('pointermove', onMove)
      window.addEventListener('pointerup', onUp)
    }

    // 中键拖拽平移(空白左键拖拽改成框选后,平移挪到中键;滚轮缩放不变)
    const startMiddlePan = (e) => {
      const scale = network.value.getScale()
      const startView = network.value.getViewPosition()
      const startX = e.clientX
      const startY = e.clientY
      const onMove = (ev) => {
        if (!network.value) return
        network.value.moveTo({
          position: { x: startView.x - (ev.clientX - startX) / scale, y: startView.y - (ev.clientY - startY) / scale },
          animation: false
        })
      }
      const onUp = () => {
        window.removeEventListener('pointermove', onMove)
        window.removeEventListener('pointerup', onUp)
      }
      window.addEventListener('pointermove', onMove)
      window.addEventListener('pointerup', onUp)
    }

    // 捕获阶段的画布 pointerdown:拦截空白左键(框选)与中键(平移)与右键(拖动平移,
    // 松手未拖动则照常弹右键菜单),其余(节点/边上的左键)原样交给 vis-network
    const onCanvasPointerDown = (e) => {
      if (!network.value) return
      if (e.button === 1) {
        // 中键:preventDefault 挡浏览器滚轮滑动,stopPropagation 不让 vis 把它当拖节点
        // (连线模式下也允许中键平移,横幅不挡导航)
        e.preventDefault()
        e.stopPropagation()
        startMiddlePan(e)
        return
      }
      if (e.button === 2) {
        // 右键:按下瞬间即压掉一切菜单来源并自行接管(平台时机不一致——Linux/GTK
        // 的 contextmenu 在"按下"就发,此时还不知道用户要不要拖,等"松手"再拦
        // 早就晚了)。语义定案:按下→清旧菜单+记录起点;松手未拖动→手动开应用
        // 菜单;拖动了→平移(全程压原生菜单)。原生菜单与 vis oncontext 由
        // bindCanvasPointerHelpers 的 contextmenu 无条件拦截统一压掉。
        e.preventDefault()
        e.stopPropagation()
        closeContextMenu()
        const hit = hitAt(e.clientX, e.clientY)
        rightPanState = {
          startX: e.clientX, startY: e.clientY, moved: false, scale: 1, view: null,
          hitNode: hit.nodeId, hitEdge: hit.edgeId,
        }
        const onMove = (ev) => {
          if (!rightPanState || !network.value) return
          if (!rightPanState.moved) {
            if (Math.hypot(ev.clientX - rightPanState.startX, ev.clientY - rightPanState.startY) <= 4) return
            rightPanState.moved = true
            rightPanDragging = true
            rightPanState.scale = network.value.getScale()
            rightPanState.view = network.value.getViewPosition()
            ev.preventDefault()
          }
          network.value.moveTo({
            position: {
              x: rightPanState.view.x - (ev.clientX - rightPanState.startX) / rightPanState.scale,
              y: rightPanState.view.y - (ev.clientY - rightPanState.startY) / rightPanState.scale,
            },
            animation: false,
          })
        }
        const onUp = (ev) => {
          window.removeEventListener('pointermove', onMove)
          window.removeEventListener('pointerup', onUp)
          const state = rightPanState
          rightPanState = null
          if (state && !state.moved && network.value) {
            // 未拖动 = 右键单击:手动打开应用右键菜单(原生菜单已被无条件拦截)
            openContextMenuAt(state.startX, state.startY, state.hitNode, state.hitEdge)
          } else {
            suppressContextMenuUntil = Date.now() + 600
            rightPanDragging = false
          }
        }
        window.addEventListener('pointermove', onMove)
        window.addEventListener('pointerup', onUp)
        return
      }
      if (e.button !== 0) return
      // 连线模式的左键(选起点/终点、点空白取消)整体交给 vis 与既有 click 逻辑
      if (props.connectMode) return
      downHadShift = e.shiftKey
      lastDownPoint = { x: e.clientX, y: e.clientY }
      const { p, nodeId, edgeId } = hitAt(e.clientX, e.clientY)
      if (nodeId === undefined && edgeId === undefined && !e.shiftKey) {
        e.preventDefault()
        e.stopPropagation()
        startBoxSelect(p, e.ctrlKey || e.metaKey)
      }
    }

    // Shift+点击 = 范围选:从锚点到该节点,按画布 x 位置排序取连续一段(LR 链式布局的自然"范围")
    const shiftRangeSelect = (endId) => {
      const pos = network.value.getPositions()
      const ordered = Object.keys(pos)
        .map((id) => ({ id, x: pos[id].x, y: pos[id].y }))
        .sort((a, b) => (a.x - b.x) || (a.y - b.y))
      const anchor = rangeAnchorId !== null && rangeAnchorId in pos ? rangeAnchorId : endId
      const idxA = ordered.findIndex((n) => n.id === anchor)
      const idxB = ordered.findIndex((n) => n.id === endId)
      if (idxA === -1 || idxB === -1) return
      const range = ordered.slice(Math.min(idxA, idxB), Math.max(idxA, idxB) + 1).map((n) => n.id)
      network.value.selectNodes(range, false)
      syncSelection()
    }

    // 捕获阶段的 DOM click:vis 的 tap 在 mouseup 就已把选中替换成被点节点,
    // 这里随后按 Shift+点击把范围恢复成锚点..该节点的连续段
    const onCanvasClickCapture = (e) => {
      if (!network.value || !e.shiftKey || e.button !== 0 || props.connectMode) return
      if (lastDownPoint && Math.hypot(e.clientX - lastDownPoint.x, e.clientY - lastDownPoint.y) > 5) return
      const { nodeId } = hitAt(e.clientX, e.clientY)
      if (nodeId === undefined) return
      e.preventDefault()
      e.stopPropagation()
      shiftRangeSelect(nodeId)
    }

    // 捕获阶段的 DOM dblclick:空白处双击 = 就地新建节点(节点上的双击不动,
    // vis 自己处理子图进入)。vis 的 doubleClick 事件在空白处收不到——空白左键
    // pointerdown 被上面的框选拦截 stopPropagation 吃掉了,这里从 DOM 层补上。
    // 连线模式下不抢(空白单击有自己的取消起点语义)。
    const onCanvasDblClickCapture = (e) => {
      if (!network.value || e.button !== 0 || props.connectMode) return
      const { p, nodeId, edgeId } = hitAt(e.clientX, e.clientY)
      if (nodeId !== undefined || edgeId !== undefined) return
      e.preventDefault()
      e.stopPropagation()
      const canvasPoint = network.value.DOMtoCanvas(p)
      emit('action', { kind: 'request-add-node-at', x: canvasPoint.x, y: canvasPoint.y })
    }

    // 右键单击松手后手动打开应用右键菜单(contextmenu DOM 事件由画布无条件拦截,
    // contextmenu DOM 事件被无条件拦截,vis 的菜单逻辑不再参与)
    const openContextMenuAt = (clientX, clientY, nodeId, edgeId) => {
      if (!network.value) return
      const domPoint = { x: clientX - networkContainer.value.getBoundingClientRect().left, y: clientY - networkContainer.value.getBoundingClientRect().top }
      const canvasPoint = network.value.DOMtoCanvas(domPoint)
      contextMenu.value = {
        visible: true,
        x: domPoint.x,
        y: domPoint.y,
        canvasX: canvasPoint.x,
        canvasY: canvasPoint.y,
        targetType: nodeId !== undefined ? 'node' : (edgeId !== undefined ? 'edge' : 'blank'),
        targetId: nodeId !== undefined ? nodeId : (edgeId !== undefined ? edgePairOf(edgeId) : null)
      }
    }

    // 原生监听只绑一次(换文件时画布实例销毁重建,但容器元素不变)
    const bindCanvasPointerHelpers = () => {
      const el = networkContainer.value
      if (!el || boundPointerEl === el) return
      boundPointerEl = el
      el.addEventListener('pointerdown', onCanvasPointerDown, true)
      el.addEventListener('click', onCanvasClickCapture, true)
      el.addEventListener('dblclick', onCanvasDblClickCapture, true)
      // 画布上 contextmenu 一律压掉(无条件,捕获层):原生菜单不弹、vis 的 oncontext
      // 不再触发 vis 的菜单逻辑,应用菜单由右键松手的 openContextMenuAt 自管)。
      // 这与平台时机无关(Linux 按下即发/Windows 松手才发,都在拦截范围内)。
      el.addEventListener('contextmenu', (e) => {
        e.preventDefault()
        e.stopPropagation()
      }, true)
      // 拖出画布后松手的兜底:suppress 窗口内的 contextmenu target 在容器外,
      // 上面容器级拦截不在其路径上,window 层再压一次
      window.addEventListener('contextmenu', (e) => {
        if (rightPanDragging || Date.now() < suppressContextMenuUntil) {
          e.preventDefault()
          e.stopPropagation()
        }
      }, true)
    }

    const initNetwork = () => {
      if (networkContainer.value && !network.value) {
        // markRaw:vis-network 9 大量使用私有字段,包上 Vue 的 reactive 代理后
        // 这些方法会抛错(选中节点后侧栏打不开就是这个问题);画布对象本就不该响应式化
        network.value = markRaw(new Network(
          networkContainer.value,
          { nodes: nodes.value, edges: edges.value },
          networkOptions
        ))

        network.value.on('select', syncSelection)
        network.value.on('deselectNode', syncSelection)
        network.value.on('afterDrawing', drawComfyNodes)
        bindCanvasPointerHelpers()

        // 双击子图节点:进入子图内部编辑(App 收到 request-enter 后换视图层);
        // 双击空白:就地新建节点,把点击处画布坐标交 App(NewNodeDialog 落该坐标)
        network.value.on('doubleClick', (params) => {
          if (params.nodes.length > 0) {
            const node = nodes.value.get(params.nodes[0])
            if (node && node.type === 'NIRGraph') {
              emit('action', { kind: 'request-enter', name: node.id })
            }
          } else {
            const p = params.pointer && params.pointer.canvas
              ? { x: params.pointer.canvas.x, y: params.pointer.canvas.y }
              : null
            emit('action', { kind: 'request-add-node-at', ...(p || {}) })
          }
        })

        // 初始层级布局稳定后冻结,编辑不再晃动
        network.value.on('stabilizationIterationsDone', freezeLayout)
        network.value.on('stabilized', freezeLayout)

        // 测试钩子:暴露 vis-network 实例给浏览器自动化(selectNodes/oncontext
        // 等调用);正常使用不受影响
        if (typeof window !== 'undefined') window.__spikevisNetwork = network.value

        // 左键点击:连线模式下选起点/终点
        network.value.on('click', (params) => {
          if (props.connectMode) {
            if (params.nodes.length > 0) {
              const id = params.nodes[0]
              if (!connectSource.value) {
                connectSource.value = id
              } else if (connectSource.value !== id) {
                emit('action', { kind: 'connect', src: connectSource.value, dst: id })
                connectSource.value = '' // 连完清空起点,便于继续连下一条
              }
            } else {
              connectSource.value = '' // 点空白取消起点
            }
          }
        })

        // 右键:vis-network 9 的 oncontext 参数只带 pointer,不含 node/edge,
        // 要自己用 getNodeAt/getEdgeAt 做 hit test(pointer.DOM 是画布容器内坐标);
        // 节点优先:边线会穿过节点盒子,节点中心同时命中两者时应弹节点菜单
        // 右键菜单不再走 vis 的 oncontext（contextmenu DOM 事件已无条件拦截，
        // 应用菜单由右键松手的 openContextMenuAt 手动打开——跨平台时机一致）
      }
    }

    // 由 vis 边 id 找回文档里的 (源, 目标) 对
    const edgePairOf = (edgeId) => {
      const e = edges.value.get(edgeId)
      return e ? [e.from, e.to] : null
    }

    // 右键命中的节点类型(子图节点才显示"展开到当前层")
    const targetNodeType = computed(() => {
      if (contextMenu.value.targetType !== 'node') return ''
      const node = nodes.value.get(contextMenu.value.targetId)
      return node ? node.type : ''
    })
    // Input/Output 是模型端口:不给剪枝入口(与侧栏的动作按钮一致)
    const targetPrunable = computed(() => !['Input', 'Output'].includes(targetNodeType.value))

    const closeContextMenu = () => {
      if (contextMenu.value.visible) contextMenu.value.visible = false
    }

    const emitAction = (action) => {
      closeContextMenu()
      emit('action', action)
    }

    const startConnectFrom = (name) => {
      closeContextMenu()
      connectSource.value = name
      emit('action', { kind: 'request-connect-mode' })
    }

    const cancelConnect = () => {
      connectSource.value = ''
      emit('action', { kind: 'request-connect-mode-off' })
    }

    // 新节点防重叠顺移：若目标点与任一已有节点包围盒相交（含连线留白），
    // 按由近到远的网格步进（先向下/向上，再向右/向左）找到最近的空闲落点
    const avoidOverlapPosition = (x, y, occupied, w = 220, h = 96) => {
      const padX = 56
      const padY = 40
      const collides = (cx, cy) => occupied.some((b) => (
        Math.abs(cx - b.x) < (w + b.w) / 2 + padX &&
        Math.abs(cy - b.y) < (h + b.h) / 2 + padY
      ))
      if (!collides(x, y)) return { x, y }
      const stepY = h + 48
      const stepX = w + 88
      for (let ring = 1; ring <= 8; ring += 1) {
        const candidates = [
          { x, y: y + ring * stepY },
          { x, y: y - ring * stepY },
          { x: x + ring * stepX, y },
          { x: x + ring * stepX, y: y + stepY },
          { x: x - ring * stepX, y },
          { x: x - ring * stepX, y: y + stepY },
          { x: x + ring * stepX, y: y - stepY },
          { x: x - ring * stepX, y: y - stepY },
        ]
        for (const c of candidates) {
          if (!collides(c.x, c.y)) return c
        }
      }
      return { x: x + stepX, y: y + stepY }
    }

    // 为新节点挑会话位置：优先会话存储（双击/粘贴/撤销恢复），否则放可见画布中心或邻居附近；
    // 全部落点均做防重叠顺移，确保新加节点绝不压在已有节点上
    const pickPositions = (adds, graphData) => {
      const adjacency = new Map()
      for (const [a, b] of graphData.edges || []) {
        if (!adjacency.has(a)) adjacency.set(a, [])
        if (!adjacency.has(b)) adjacency.set(b, [])
        adjacency.get(a).push(b)
        adjacency.get(b).push(a)
      }
      // 收集画布上现有节点包围盒（用于防重叠检测）
      const occupied = []
      if (network.value) {
        const existingPos = network.value.getPositions()
        for (const id of Object.keys(existingPos)) {
          const body = network.value.body && network.value.body.nodes ? network.value.body.nodes[id] : null
          occupied.push({
            x: existingPos[id].x,
            y: existingPos[id].y,
            w: (body && body.shape && body.shape.width) || (body && body.width) || 220,
            h: (body && body.shape && body.shape.height) || (body && body.height) || 96,
          })
        }
      }
      const center = getViewCenter()
      adds.forEach((item, i) => {
        const stored = positionStore.get(posKey(item.id))
        let targetX
        let targetY
        if (stored) {
          targetX = stored.x
          targetY = stored.y
        } else {
          const known = (adjacency.get(item.id) || []).filter((nid) => positionStore.has(posKey(nid)))
          let base = center
          if (known.length > 0) {
            let sx = 0
            let sy = 0
            for (const nid of known) {
              sx += positionStore.get(posKey(nid)).x
              sy += positionStore.get(posKey(nid)).y
            }
            base = { x: sx / known.length, y: sy / known.length }
          }
          const spread = adds.length > 1 ? (i - (adds.length - 1) / 2) * 260 : 0
          targetX = base.x + spread
          targetY = base.y + (known.length > 0 ? 140 : 0)
        }
        const placed = avoidOverlapPosition(targetX, targetY, occupied)
        item.x = placed.x
        item.y = placed.y
        occupied.push({ x: placed.x, y: placed.y, w: 220, h: 96 })
      })
    }

    // 载入图数据。reset = true 表示换了文件(sessionKey 变了):清空重来,
    // 重新跑层级布局;否则差量更新——保留没动的节点位置,只增删改有变化的项。
    const loadGraphData = (graphData, reset = false) => {
      const changedSet = new Set(props.changedNames)
      const issueSet = new Set(props.issueNodes)
      const issueEdgeSet = new Set(props.issueEdges)
      // 有问题边的端点也标红
      for (const key of issueEdgeSet) {
        const [a, b] = key.split('->')
        issueSet.add(a)
        issueSet.add(b)
      }
      // 仿真着色的输入(空对象按"未开启"处理):发放率冷热边框 + 超阈值偏差红虚线框
      const simRates = props.simRates && Object.keys(props.simRates).length > 0 ? props.simRates : null
      const simDiffs = props.simDiff && Object.keys(props.simDiff).length > 0 ? props.simDiff : null
      const simThreshold = Number(props.simDiffThreshold) || 1e-3

      const nodeData = []
      Object.entries(graphData.nodes).forEach(([nodeId, node]) => {
        const isIssue = issueSet.has(nodeId)
        const isChanged = changedSet.has(nodeId)
        const baseColor = getNodeColor(node.type)
        let color = baseColor
        if (isChanged) {
          color = { ...baseColor, border: themeColor('--sv-node-border-changed') }
        }
        if (isIssue) {
          const issueBg = themeColor('--sv-bg-node-issue')
          const issueBorder = themeColor('--sv-node-border-issue')
          color = {
            background: issueBg,
            border: issueBorder,
            highlight: { background: issueBg, border: issueBorder },
            hover: { background: issueBg, border: issueBorder }
          }
        }
        // 仿真着色(优先级:校验问题 > 已修改 > 仿真,问题标记不被覆盖):
        // 有发放率时边框冷到热;偏差超阈值时改红虚线框,并在悬停 title 写偏差
        const simRate = simRates ? simRates[nodeId] : undefined
        const simDev = simDiffs ? simDiffs[nodeId] : undefined
        const simOver = simDev !== undefined && Number.isFinite(simDev) && simDev > simThreshold
        if (!isIssue && !isChanged && simRate !== undefined) {
          color = { ...baseColor, border: rateColor(simRate) }
        }
        if (!isIssue && simOver) {
          color = { ...baseColor, border: themeColor('--sv-node-border-issue') }
        }
        const marks = []
        if (isIssue) marks.push(t('canvas.markIssue'))
        if (isChanged) marks.push(t('canvas.markChanged'))
        const simMarks = []
        if (simRate !== undefined) simMarks.push(t('sim.rateTooltip', { value: format3Sig(simRate) }))
        if (simOver) simMarks.push(t('sim.diffTooltip', { value: format3Sig(simDev) }))
        const allMarks = marks.concat(simMarks)
        const transparent = 'rgba(0, 0, 0, 0)'
        const catColor = categoryTitleColor(node.type)
        nodeData.push({
          id: nodeId,
          // 底层透明 box 仅用于撑开精确碰撞盒尺寸；视觉由 drawComfyNodes 绘制
          label: nodeDisplayLabel(node),
          type: node.type,
          inputText: node.inputText || t('canvas.unknown'),
          outputText: node.outputText || t('canvas.unknown'),
          params: node.params || [],
          metadataText: node.metadataText || {},
          childCount: node.childCount || 0,
          font: nodeFont(node.type),
          color: {
            background: transparent,
            border: transparent,
            highlight: { background: transparent, border: transparent },
            hover: { background: transparent, border: transparent }
          },
          borderWidth: 1,
          title: allMarks.length > 0 ? `${nodeId}(${allMarks.join(', ')})` : nodeId,
          _card: {
            meta: nodeMetaText(node),
            catColor,
            isIssue,
            isChanged,
            simRate,
            simOver,
            rateCol: simRate !== undefined ? rateColor(simRate) : '',
          }
        })
      })

      // 边 id 用"源->目标":按源节点类别着色，选中/悬停高亮，校验错边标红
      const edgeData = []
      const issueEdgeColor = themeColor('--sv-edge-issue')
      graphData.edges.forEach((edge) => {
        const key = `${edge[0]}->${edge[1]}`
        const isIssue = issueEdgeSet.has(key)
        const srcNode = graphData.nodes[edge[0]]
        const catCol = srcNode ? categoryTitleColor(srcNode.type) : themeColor('--sv-edge')
        edgeData.push({
          id: key,
          from: edge[0],
          to: edge[1],
          color: isIssue
            ? { color: issueEdgeColor, highlight: issueEdgeColor, hover: issueEdgeColor }
            : { color: hexToRgba(catCol, 0.72), highlight: '#ffffff', hover: catCol },
          width: isIssue ? 3 : 2.2,
          title: isIssue ? t('canvas.edgeIssueTooltip') : undefined
        })
      })

      if (reset) {
        positionStore.clear()
        physicsFrozen.value = false
        nodes.value.clear()
        edges.value.clear()
        if (network.value) {
          // 换了文件:整个销毁重建画布实例。根因:同一实例上 setOptions 把
          // layout/physics 关了再开存在竞态——clear 空数据集时物理立刻"稳定"
          // 触发一次冻结,之后重新打开物理的第二次 stabilized 又被冻结守卫
          // 跳过,布局没重跑,节点被纯物理收敛挤成一团(实测 3 节点中心距从
          // 280 压到 138)。销毁重建让初始层级布局确定性地跑一遍。
          network.value.destroy()
          network.value = null
        }
        pickPositionsInitial(nodeData)
        nodes.value.add(nodeData)
        edges.value.add(edgeData)
        // 层级布局在数据加入时同步给出初始位置;冻结/重叠检测/视图适配放在
        // nextTick(实例重建完成之后)确定性执行,不依赖物理稳定事件
        // (实测同一会话里 stabilized 事件的时序不可靠)。fit 带最小缩放下限。
        // 冻结确定性执行(freezeLayout 内含 resolveOverlaps/fit/capture,
        // physicsFrozen 守卫保证事件驱动的兜底冻结不重复):否则载入后头几秒内
        // 层级布局仍开着,任何差量更新(粘贴/双击新建/撤销重做)都会触发整体重排,
        // 会话位置存储(粘贴 +24、就地新建落点)就全被冲掉。
        // 双层 nextTick:重排路径的挂载回调在 initNetwork 的 nextTick 之前注册
        // (FIFO 先执行),此时实例还没建,多排一拍保证冻结发生在实例就绪后。
        nextTick(() => {
          nextTick(() => {
            if (!network.value) return
            freezeLayout()
          })
        })
        return
      }

      // 差量更新:已有节点 update(不传 x/y,vis 保留原坐标),新增的按会话位置摆
      const existingIds = new Set(nodes.value.getIds())
      const desiredIds = new Set(nodeData.map((n) => n.id))
      const adds = []
      for (const item of nodeData) {
        if (existingIds.has(item.id)) {
          nodes.value.update(item)
        } else {
          adds.push(item)
        }
      }
      const removals = [...existingIds].filter((id) => !desiredIds.has(id))
      pickPositions(adds, graphData)
      if (adds.length > 0) nodes.value.add(adds)
      if (removals.length > 0) nodes.value.remove(removals)

      const existingEdgeIds = new Set(edges.value.getIds())
      const desiredEdgeIds = new Set(edgeData.map((e) => e.id))
      const edgeAdds = []
      for (const e of edgeData) {
        if (existingEdgeIds.has(e.id)) {
          edges.value.update(e)
        } else {
          edgeAdds.push(e)
        }
      }
      const staleEdges = [...existingEdgeIds].filter((id) => !desiredEdgeIds.has(id))
      if (edgeAdds.length > 0) edges.value.add(edgeAdds)
      if (staleEdges.length > 0) edges.value.remove(staleEdges)

      // 有节点被删时清掉悬空选中:vis 不会因节点从数据集移除而自动取消选中,
      // 残留的旧 id 会让"Delete 再删一次"这类多选动作扑空报错
      if (removals.length > 0) {
        network.value.unselectAll()
        syncSelection()
      }

      nextTick(capturePositions)
    }

    // 整体重排路径:全部交给层级布局,不预设坐标
    const pickPositionsInitial = (nodeData) => {
      for (const item of nodeData) {
        delete item.x
        delete item.y
      }
    }

    // 根据节点类别生成卡片配色:统一深色卡面 + 类别色标题(标题色放进 font.bold),
    // 边框、悬停、选中态走主题变量。
    const getNodeColor = (nodeType) => {
      return {
        background: themeColor('--sv-bg-node'),
        border: themeColor('--sv-node-border'),
        highlight: {
          background: themeColor('--sv-bg-node-selected'),
          border: themeColor('--sv-node-border-selected')
        },
        hover: {
          background: themeColor('--sv-bg-node-hover'),
          border: themeColor('--sv-node-border-hover')
        }
      }
    }
    const categoryTitleColor = (nodeType) => themeColor(CATEGORY_VAR[CATEGORY_OF[nodeType] || 'other'])

    // 卡片小字:子图显示子节点数,其余显示第一个带 shape 的参数(通道数/形状)
    const nodeMetaText = (node) => {
      if (node.type === 'NIRGraph') return t('canvas.childCount', { n: node.childCount || 0 })
      const shaped = (node.params || []).find((p) => Array.isArray(p.shape) && p.shape.length > 0)
      return shaped ? `[${shaped.shape.join(', ')}]` : ''
    }

    // 画布节点标签:第一行类型名(类别色粗体)做标题,第二行节点名,小字放形状/子图信息
    const nodeDisplayLabel = (node) => {
      const meta = nodeMetaText(node)
      return meta
        ? `<b>${node.type}</b>\n${node.id}\n<code>${meta}</code>`
        : `<b>${node.type}</b>\n${node.id}`
    }

    // 节点级字体：底层 box 文本透明，仅用于给 vis-network 计算足够宽的碰撞盒
    const nodeFont = () => ({
      multi: 'html',
      size: Number(cssVar('--sv-node-font-name')) || 15,
      face: themeColor('--sv-font'),
      color: 'rgba(0, 0, 0, 0)',
      bold: { size: Number(cssVar('--sv-node-font-title')) || 16, face: themeColor('--sv-font'), color: 'rgba(0, 0, 0, 0)', mod: 'bold' },
      mono: { size: Number(cssVar('--sv-node-font-meta')) || 13, face: themeColor('--sv-font-mono'), color: 'rgba(0, 0, 0, 0)', mod: 'monospace' }
    })

    const handleDragOver = (e) => {
      e.preventDefault()
      e.stopPropagation()
      e.currentTarget.classList.add('drag-over')
    }

    const handleDragLeave = (e) => {
      e.preventDefault()
      e.stopPropagation()
      const rect = e.currentTarget.getBoundingClientRect()
      const x = e.clientX
      const y = e.clientY
      if (x < rect.left || x > rect.right || y < rect.top || y > rect.bottom) {
        e.currentTarget.classList.remove('drag-over')
      }
    }

    // 节点面板拖拽落点：用 PALETTE_DRAG_MIME 区分外部文件拖入，不触发窗口级打开文件
    const hasPaletteType = (e) => !!(e.dataTransfer && [...(e.dataTransfer.types || [])].includes(PALETTE_DRAG_MIME))
    const handlePaletteDragOver = (e) => {
      if (!hasPaletteType(e)) return
      e.preventDefault()
      e.stopPropagation()
      e.dataTransfer.dropEffect = 'copy'
    }
    const handlePaletteDrop = (e) => {
      if (!hasPaletteType(e)) return
      e.preventDefault()
      e.stopPropagation()
      const type = e.dataTransfer.getData(PALETTE_DRAG_MIME)
      if (!type || !networkContainer.value) return
      let pos = { x: 0, y: 0 }
      if (network.value) {
        const rect = networkContainer.value.getBoundingClientRect()
        pos = network.value.DOMtoCanvas({ x: e.clientX - rect.left, y: e.clientY - rect.top })
      }
      emit('action', { kind: 'request-palette-drop', type, x: pos.x, y: pos.y })
    }

    /** 取当前可见画布区域中心的画布坐标（按 N 键 / 点击节点库新建用，落在左右栏之间） */
    const getViewCenter = () => {
      if (!network.value) return { x: 0, y: 0 }
      if (!networkContainer.value) return network.value.getViewPosition()
      const rect = networkContainer.value.getBoundingClientRect()
      const left = Math.max(0, Number(props.viewportInset && props.viewportInset.left) || 0)
      const right = Math.max(0, Number(props.viewportInset && props.viewportInset.right) || 0)
      const visX = left + Math.max(0, rect.width - left - right) / 2
      const visY = rect.height / 2
      return network.value.DOMtoCanvas({ x: visX, y: visY })
    }

    const exportImage = () => {
      if (network.value && networkContainer.value) {
        const canvas = networkContainer.value.querySelector('canvas')
        if (canvas) {
          const link = document.createElement('a')
          link.download = 'nir-graph.png'
          link.href = canvas.toDataURL()
          link.click()
        }
      }
    }

    // 连线模式开关或被禁用时,清掉内部起点
    watch(() => props.connectMode, (active) => {
      if (!active) connectSource.value = ''
    })

    // ---------- 快捷键动作：画布侧的缩放/全景/全选/搜索/位置登记 ----------
    // 这些方法经 App.vue 的 canvasMethod 查表分派（语义 id -> 方法名），键位定义
    // 在 src/io/keymaps.js；本组件不感知键位，只提供能力。

    /** 缩放步进（Ctrl+= / Ctrl+-）：以当前视图中心为锚，scale × factor（步进 1.25） */
    const zoomStep = (factor) => {
      if (!network.value) return
      const scale = network.value.getScale() * factor
      const center = network.value.getViewPosition()
      network.value.moveTo({ position: center, scale, animation: false })
    }

    /** 缩放 100%（Ctrl+0）：视图中心不动，scale 归一 */
    const zoomReset = () => {
      if (!network.value) return
      const center = network.value.getViewPosition()
      network.value.moveTo({ position: center, scale: 1, animation: false })
    }

    /** Fit 全景（Shift+1）：在左右浮层之间的可视画布内完整展示全图 */
    const fitAll = () => {
      fitToVisibleArea()
    }

    /** 缩放到选中（Shift+2）：fit 选中节点集合；无选中则等同全景 */
    const fitSelection = () => {
      if (!network.value) return
      const ids = network.value.getSelectedNodes()
      if (ids.length === 0) {
        network.value.fit({ animation: false })
        return
      }
      network.value.fit({ nodes: ids, animation: false })
    }

    /** 全选节点（Ctrl+A） */
    const selectAllNodes = () => {
      if (!network.value) return
      network.value.selectNodes(nodes.value.getIds(), false)
      syncSelection()
    }

    /** 读指定节点的当前画布坐标（内部剪贴板复制用；返回 {id: {x, y}}） */
    const getPositionsOf = (ids) => {
      if (!network.value) return {}
      const all = network.value.getPositions()
      const out = {}
      for (const id of ids || []) {
        if (id in all) out[id] = { x: all[id].x, y: all[id].y }
      }
      return out
    }

    /** 预登记一个节点的会话位置（粘贴/就地新建用；差量更新时 pickPositions 优先取它） */
    const stagePosition = (id, x, y) => {
      positionStore.set(posKey(id), { x, y })
    }

    /** 节点搜索（Ctrl+F）：返回名字含关键词的节点 id 清单（大小写不敏感） */
    const searchNodes = (query) => {
      const q = String(query || '').trim().toLowerCase()
      if (!q) return []
      return nodes.value.getIds().filter((id) => id.toLowerCase().includes(q))
    }

    /** 高亮一组节点（搜索实时匹配：走 vis 选中态）；空清单 = 清空选中 */
    const highlightNodes = (ids) => {
      if (!network.value) return
      if (ids && ids.length > 0) network.value.selectNodes(ids, false)
      else network.value.unselectAll()
      syncSelection()
    }

    /** 选中并居中一个节点（搜索 Enter）：scale 不低于 1，保证可读 */
    const focusNode = (id) => {
      if (!network.value) return
      network.value.selectNodes([id], false)
      syncSelection()
      const pos = network.value.getPosition(id)
      network.value.moveTo({
        position: pos,
        scale: Math.max(network.value.getScale(), 1),
        animation: false,
      })
    }

    // 模型或标记变化:换了文件(sessionKey 变)或换了视图层(viewKey 变)整体重排,
    // 否则差量更新保持位置;仿真结果(simRates/simDiff/阈值)变化走同一条差量路径,
    // 只刷颜色不动布局
    watch(() => [props.modelData, props.changedNames, props.issueNodes, props.issueEdges, props.viewKey,
      props.simRates, props.simDiff, props.simDiffThreshold],
      (newData) => {
        if (newData[0]) {
          const reset = lastSessionKey !== props.sessionKey || lastViewKey !== props.viewKey
          lastSessionKey = props.sessionKey
          lastViewKey = props.viewKey
          loadGraphData(newData[0], reset)
          nextTick(() => {
            if (!network.value && networkContainer.value) {
              initNetwork()
            }
          })
        }
      }, { immediate: true })

    watch(() => props.hasModel, (hasModel) => {
      if (hasModel && !network.value && networkContainer.value) {
        nextTick(() => {
          initNetwork()
        })
      }
    })

    // 左右浮层展开/收起/拖宽时做一次 fitToVisibleArea，把全部节点放进当前可见区域并留边距；
    // 仅在浮层占位实际变化那一刻触发（rAF 合并连续拖拽帧），不会打断用户手动缩放/平移。
    let fitRafId = 0
    const scheduleVisibleFit = () => {
      if (fitRafId) cancelAnimationFrame(fitRafId)
      fitRafId = requestAnimationFrame(() => {
        fitRafId = 0
        if (network.value && props.hasModel) fitToVisibleArea()
      })
    }
    watch(
      () => [
        Number(props.viewportInset && props.viewportInset.left) || 0,
        Number(props.viewportInset && props.viewportInset.right) || 0,
      ],
      ([nextL, nextR], [prevL, prevR]) => {
        if (!network.value || prevL === undefined) return
        if (nextL === prevL && nextR === prevR) return
        scheduleVisibleFit()
      }
    )

    // 窗口缩放时重新适配可见区域（防抖，避免频繁重算）
    let resizeTimer = null
    let lastWinW = typeof window !== 'undefined' ? window.innerWidth : 0
    let lastWinH = typeof window !== 'undefined' ? window.innerHeight : 0
    const onWindowResize = () => {
      if (window.innerWidth === lastWinW && window.innerHeight === lastWinH) return
      lastWinW = window.innerWidth
      lastWinH = window.innerHeight
      if (resizeTimer) clearTimeout(resizeTimer)
      resizeTimer = setTimeout(() => {
        resizeTimer = null
        if (network.value && props.hasModel) fitToVisibleArea()
      }, 80)
    }

    onMounted(() => {
      window.addEventListener('resize', onWindowResize)
    })

    onUnmounted(() => {
      window.removeEventListener('resize', onWindowResize)
      if (fitRafId) cancelAnimationFrame(fitRafId)
      if (resizeTimer) clearTimeout(resizeTimer)
    })

    return {
      networkContainer,
      boxRect,
      boxRectStyle,
      exportImage,
      handleDragOver,
      handleDragLeave,
      handlePaletteDragOver,
      handlePaletteDrop,
      getViewCenter,
      contextMenu,
      closeContextMenu,
      emitAction,
      startConnectFrom,
      cancelConnect,
      connectSource,
      selectedIds,
      targetNodeType,
      targetPrunable,
      // 快捷键动作（App.vue 的 canvasMethod 经模板 ref 调用）
      zoomStep,
      zoomReset,
      fitAll,
      fitSelection,
      selectAllNodes,
      getPositionsOf,
      stagePosition,
      searchNodes,
      highlightNodes,
      focusNode,
      t
    }
  }
}
</script>

<style scoped>
.network-canvas {
  width: 100%;
  height: 100%;
  position: relative;
  margin: 0;
  padding: 0;
}

.drop-zone {
  width: 100%;
  height: 100%;
  display: flex;
  align-items: center;
  justify-content: center;
  /* 空状态与画布同底，叠加 ComfyUI 点阵网格 */
  background-color: var(--sv-bg-canvas);
  background-image: radial-gradient(circle, var(--sv-grid-dot) 1.15px, transparent 1.15px);
  background-size: var(--sv-grid-size) var(--sv-grid-size);
  transition: background-color 0.2s ease;
  cursor: pointer;
  margin: 0;
  padding: 0;
}

.drop-zone:hover,
.drop-zone.drag-over {
  background-color: var(--sv-bg-panel);
}

.drop-content {
  text-align: center;
  color: var(--sv-text-secondary);
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 24px;
}

.logo {
  display: flex;
  align-items: center;
  gap: 12px;
  font-family: var(--sv-font);
}

.logo-text {
  font-size: 60px;
  font-weight: 400;
  color: var(--sv-text-secondary);
  letter-spacing: 0.5px;
}

.logo-icon {
  width: 60px;
  height: 60px;
  color: var(--sv-primary-hover);
  display: flex;
  align-items: center;
  justify-content: center;
}

.logo-icon svg {
  width: 100%;
  height: 100%;
}

.open-button {
  background: var(--sv-bg-node);
  border: 1px solid var(--sv-border-strong);
  border-radius: var(--sv-radius);
  padding: 12px 24px;
  font-size: 14px;
  color: var(--sv-text-regular);
  cursor: pointer;
  transition: background-color 0.15s ease, border-color 0.15s ease;
  font-family: var(--sv-font);
  box-shadow: var(--sv-shadow-panel);
}

.open-button:hover {
  background: var(--sv-bg-node-hover);
  border-color: var(--sv-border-strong);
}

.open-button:active {
  transform: translateY(1px);
}

.network-wrap {
  width: 100%;
  height: 100%;
  position: relative;
  margin: 0;
  padding: 0;
}

.network-container {
  position: absolute;
  inset: 0;
  /* 深色画布 + ComfyUI 点阵网格(vis-network 的 canvas 透明,网格从这里透出) */
  background-color: var(--sv-bg-canvas);
  background-image: radial-gradient(circle, var(--sv-grid-dot) 1.15px, transparent 1.15px);
  background-size: var(--sv-grid-size) var(--sv-grid-size);
  margin: 0;
  padding: 0;
}

/* 空白处拖拽框选的矩形(模板渲染的响应式元素,v-if 控制显隐) */
.sv-box-select {
  position: absolute;
  z-index: 1200;
  border: 1px dashed var(--sv-primary-hover);
  /* 主题色 8% 透明填充;不支持 color-mix 的浏览器回退为纯虚线框 */
  background: transparent;
  background: color-mix(in srgb, var(--sv-primary-hover) 8%, transparent);
  pointer-events: none;
}

.connect-banner {
  position: absolute;
  /* 挂在画布底部上方:顶部是状态条/面包屑浮层,顶部横幅会压住它们(与 toast 同区,略高一点) */
  bottom: 96px;
  left: 50%;
  transform: translateX(-50%);
  z-index: 1500;
  background: var(--sv-bg-panel);
  border: 1px solid var(--sv-primary);
  border-radius: var(--sv-radius);
  padding: 8px 14px;
  display: flex;
  align-items: center;
  gap: 12px;
  color: var(--sv-primary-hover);
  font-size: 14px;
  box-shadow: var(--sv-shadow-pop);
}

.banner-button {
  background: var(--sv-bg-node);
  border: 1px solid var(--sv-border-strong);
  border-radius: 6px;
  padding: 4px 12px;
  cursor: pointer;
  color: var(--sv-text-regular);
  font-size: 14px;
  font-family: var(--sv-font);
}

.banner-button:hover {
  background: var(--sv-bg-node-hover);
  color: var(--sv-text-primary);
}

.context-menu {
  position: absolute;
  z-index: 2000;
  background: var(--sv-bg-overlay);
  border: 1px solid var(--sv-border-strong);
  border-radius: var(--sv-radius);
  box-shadow: var(--sv-shadow-pop);
  min-width: 160px;
  overflow: hidden;
  padding: 4px 0;
}

.context-item {
  padding: 8px 16px;
  cursor: pointer;
  font-size: 14px;
  color: var(--sv-text-regular);
}

.context-item:hover {
  background: var(--sv-bg-node-hover);
  color: var(--sv-text-primary);
}

.context-item.danger {
  color: var(--sv-danger);
}
</style>
