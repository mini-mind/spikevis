<template>
  <el-dialog
    :model-value="visible"
    :title="t('onnx.title')"
    width="640px"
    :close-on-click-modal="false"
    @close="$emit('close')"
  >
    <!-- 文件名一行带过 -->
    <p class="onnx-lead">{{ t('onnx.fileName') }}：{{ fileName || '-' }}</p>

    <!-- 转换失败（convertOnnxToNir 抛错）：内联错误清单，对话框保持打开可改选项或取消 -->
    <template v-if="errorLines">
      <el-alert type="error" :closable="false" :title="errorLines.title" class="onnx-error" />
      <div class="onnx-error-lines">
        <div v-for="(line, i) in errorLines.lines" :key="i" class="onnx-error-line">{{ line }}</div>
      </div>
    </template>

    <el-form label-width="110px" size="small">
      <el-form-item :label="t('onnx.reluHandling')">
        <el-radio-group v-model="reluMode">
          <el-radio label="threshold">{{ t('onnx.reluThreshold') }}</el-radio>
          <el-radio label="lif">{{ t('onnx.reluLif') }}</el-radio>
        </el-radio-group>
      </el-form-item>
      <template v-if="reluMode === 'lif'">
        <el-form-item :label="t('onnx.lifParams')">
          <span class="onnx-param">
            <span class="onnx-param-label">{{ t('onnx.vThreshold') }}</span>
            <el-input-number v-model="vThreshold" :step="0.1" :min="0" />
          </span>
          <span class="onnx-param">
            <span class="onnx-param-label">{{ t('onnx.tau') }}</span>
            <el-input-number v-model="tau" :step="0.01" :min="0" />
          </span>
        </el-form-item>
        <el-form-item v-if="!paramsOk" :label="' '">
          <span class="onnx-param-error">{{ t('onnx.invalidParam') }}</span>
        </el-form-item>
      </template>
    </el-form>

    <!-- 支持范围提示区：直接读 core/onnx 的单一事实源（ONNX_OP_MAP / UNSUPPORTED_COMMON_OPS） -->
    <div class="onnx-scope">
      <div class="onnx-scope-title">{{ t('onnx.supportTitle') }}</div>
      <div v-for="entry in opMapRows" :key="entry.onnxOp" class="onnx-scope-row">
        <span class="onnx-scope-op">{{ entry.onnxOp }}</span>
        <span class="onnx-scope-arrow">→</span>
        <span class="onnx-scope-target">{{ entry.target }}</span>
        <span class="onnx-scope-status">{{ entry.statusText }}</span>
      </div>
      <div class="onnx-scope-title onnx-scope-title-unsup">{{ t('onnx.unsupportedTitle') }}</div>
      <div v-for="row in unsupportedRows" :key="row.op" class="onnx-scope-row onnx-scope-row-unsup">
        <span class="onnx-scope-op">{{ row.op }}</span>
        <span class="onnx-scope-reason">{{ row.reason }}</span>
      </div>
    </div>

    <template #footer>
      <el-button @click="$emit('close')">{{ t('common.cancel') }}</el-button>
      <el-button type="primary" :disabled="!paramsOk" @click="confirm">{{ t('onnx.importBtn') }}</el-button>
    </template>
  </el-dialog>
</template>

<script>
/**
 * OnnxImportDialog：ONNX 导入选项对话框（P4 交付物 B；模式仿 PruneDialog）。
 *
 * 职责：
 *  - 选项：ReLU 处理（默认"映射为阈值单元 Threshold"，可切"转为脉冲神经元 LIF"）；
 *    LIF 模式下 vThreshold / tau 数值输入（默认 1.0 / 0.02，校验 > 0，不合法禁用确认）；
 *  - 支持范围提示区：直接读 core/onnx/map.js 的 ONNX_OP_MAP（算子 -> 目标单元 +
 *    转换方式）与 UNSUPPORTED_COMMON_OPS（常见拒绝清单 + 一句原因），双语渲染
 *    （算子目标单元名走 opLabels 的 tOp；拒绝原因按 op 名查 onnx.unsup.*，缺键回退
 *    核心层中文原文 tOr）；
 *  - 转换失败内联展示（error prop 非 null 时列错误行，文案经 io/onnxImport.js），
 *    对话框保持打开：用户可改选项重试或取消；取消 = 不载入（App 侧清 pending）。
 *  - 确认只上报 { reluAsLif, vThreshold, tau }；解析与转换都在 App 层做（本组件无 IO）。
 */
import { ref, computed, watch } from 'vue';
import { ONNX_OP_MAP, UNSUPPORTED_COMMON_OPS } from '../core/onnx/index.js';
import { t, tOp, tOr } from '../i18n/index.js';
import { onnxErrorLines } from '../io/onnxImport.js';

/** ONNX_OP_MAP.status -> 状态文案 key */
const STATUS_KEYS = {
  'direct': 'onnx.statusDirect',
  'needs-fusion': 'onnx.statusNeedsFusion',
  'optional-lif': 'onnx.statusOptionalLif',
};

export default {
  name: 'OnnxImportDialog',
  props: {
    visible: { type: Boolean, default: false },
    /** 待导入的 ONNX 文件名（展示用） */
    fileName: { type: String, default: '' },
    /** 转换错误（OnnxConversionError 或其他 Error；null = 无错） */
    error: { type: Object, default: null },
  },
  emits: ['close', 'confirm'],
  setup(props, { emit }) {
    const reluMode = ref('threshold'); // 'threshold' | 'lif'
    const vThreshold = ref(1.0);
    const tau = ref(0.02);

    // 每次打开重置默认选项并清掉上次的错误展示（错误对象由 App 在重试/重开时更新）
    watch(() => props.visible, (v) => {
      if (v) {
        reluMode.value = 'threshold';
        vThreshold.value = 1.0;
        tau.value = 0.02;
      }
    });

    /** LIF 参数校验：必须 > 0（el-input-number 的 :min=0 允许 0，这里收紧） */
    const paramsOk = computed(() => reluMode.value !== 'lif' || (vThreshold.value > 0 && tau.value > 0));

    /** 支持清单行：算子 -> 目标单元（tOp 双语；"Conv1d / Conv2d" 拆开各自翻译；
        nirType 为空 = 内联/融合处理，不生成独立节点） */
    const opMapRows = ONNX_OP_MAP.map((entry) => {
      let target;
      if (!entry.nirType) {
        target = t('onnx.inlineNote');
      } else {
        target = entry.nirType.split('/').map((s) => tOp(s.trim())).join(' / ');
      }
      const statusText = STATUS_KEYS[entry.status] ? t(STATUS_KEYS[entry.status]) : entry.status;
      return { onnxOp: entry.onnxOp, target, statusText };
    });

    /** 常见拒绝清单行：原因按 op 名查 i18n（双语），缺键回退核心层中文原文 */
    const unsupportedRows = UNSUPPORTED_COMMON_OPS.map((row) => ({
      op: row.op,
      reason: tOr(`onnx.unsup.${row.op}`, row.reason),
    }));

    /** 错误文案行（每次渲染现算，locale 切换即时刷新；null = 无错不显示） */
    const errorLines = computed(() => (props.error ? onnxErrorLines(props.error) : null));

    const confirm = () => {
      if (!paramsOk.value) return;
      emit('confirm', {
        reluAsLif: reluMode.value === 'lif',
        vThreshold: vThreshold.value,
        tau: tau.value,
      });
    };

    return {
      t,
      reluMode,
      vThreshold,
      tau,
      paramsOk,
      opMapRows,
      unsupportedRows,
      errorLines,
      confirm,
    };
  },
};
</script>

<style scoped>
.onnx-lead {
  margin: 4px 0 10px;
  font-size: 14px;
  color: var(--sv-text-regular);
  font-family: var(--sv-font-mono);
  word-break: break-all;
}

.onnx-error {
  margin-bottom: 8px;
}

.onnx-error-lines {
  max-height: 160px;
  overflow-y: auto;
  border: 1px solid var(--sv-border);
  border-radius: var(--sv-radius);
  background: var(--sv-bg-input);
  padding: 8px 12px;
  margin-bottom: 10px;
}

.onnx-error-line {
  font-size: 13px;
  color: var(--sv-danger);
  line-height: 1.7;
  word-break: break-all;
}

.onnx-param {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  margin-right: 16px;
}

.onnx-param-label {
  font-size: 13px;
  color: var(--sv-text-secondary);
}

.onnx-param-error {
  font-size: 13px;
  color: var(--sv-danger);
}

/* 支持范围提示区 */
.onnx-scope {
  border: 1px solid var(--sv-border);
  border-radius: var(--sv-radius);
  padding: 10px 12px;
  max-height: 240px;
  overflow-y: auto;
  background: var(--sv-bg-input);
}

.onnx-scope-title {
  font-weight: 600;
  font-size: 13px;
  color: var(--sv-text-primary);
  margin-bottom: 6px;
}

.onnx-scope-title-unsup {
  margin-top: 12px;
  color: var(--sv-warning-bright);
}

.onnx-scope-row {
  display: flex;
  align-items: baseline;
  gap: 8px;
  font-size: 13px;
  line-height: 1.8;
  color: var(--sv-text-regular);
}

.onnx-scope-op {
  flex: none;
  min-width: 130px;
  font-family: var(--sv-font-mono);
  color: var(--sv-text-primary);
}

.onnx-scope-arrow {
  flex: none;
  color: var(--sv-text-secondary);
}

.onnx-scope-target {
  flex: 1 1 auto;
  min-width: 0;
}

.onnx-scope-status {
  flex: none;
  font-size: 12px;
  color: var(--sv-text-secondary);
}

.onnx-scope-row-unsup {
  color: var(--sv-text-secondary);
}

.onnx-scope-reason {
  flex: 1 1 auto;
  min-width: 0;
  word-break: break-all;
}
</style>
