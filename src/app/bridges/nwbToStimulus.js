/**
 * 桥 1 适配：NWB 会话只读接口 -> SimPanel 的"真实放电刺激源"（分层轮新增）。
 *
 * 原 SimPanel 直接持有 NWB 会话适配器（:nwb-source prop）并 import
 * src/core/sim/spikeBinning.js 自己分箱——NWB 的存在感漏进了 sim 模块。
 * 现在分箱与校验搬进本适配模块：SimPanel 只消费"给我某个刺激源的
 * Float32Array"这个窄接口（stimulusService），不知道 NWB 的存在。
 *
 * 生成逻辑、校验顺序、错误码与文案（sim.spikes* 的 i18n 键）与原
 * SimPanel.buildSpikeInput 逐字一致——迁移不改行为。
 *
 * @typedef {Object} SpikeStimulusParams
 * @property {string} inputName Input 节点名（报错文案里指名）
 * @property {number} channels 输入通道数（刺激数组的第二维）
 * @property {number[]} unitRows 选中的单元行号（按选择顺序填入通道）
 * @property {number} dt 步长（秒）
 * @property {number} steps 步数
 * @property {number} t0 时间窗起点（秒）
 * @property {number} weight 每通道电流权重（脉冲 0/1 → 电流幅值）
 * @typedef {Object} StimulusService
 * @property {import('vue').ComputedRef<{unitsCount:number, unitIds:number[]}|null>} source 当前刺激源（null = 没有可用源；SimPanel 据此禁用 spikes 选项）
 * @property {(p:SpikeStimulusParams)=>Float32Array} buildSpikeStimulus 生成 (steps × channels) 的刺激数组；参数非法抛 SimError('bad-input')
 */

import { computed } from 'vue';
import { SimError } from '../../core/sim/index.js';
import { binUnits } from '../../core/sim/spikeBinning.js';
import { t } from '../../i18n/index.js';

/**
 * @param {{ nwb: import('../services/nwbService.js').NwbService }} deps
 * @returns {StimulusService}
 */
export function createStimulusService({ nwb }) {
  // SimPanel 看得到的窄接口：只有单元数与 id 清单（getSpikeTimes 不外泄——读放电只发生在桥内）
  const source = computed(() => {
    const s = nwb.session.value;
    if (!s) return null;
    return { unitsCount: s.unitsCount, unitIds: s.unitIds };
  });

  /** spikes 刺激生成：选中单元分箱成 0/1 脉冲 → 按权重缩放成电流 → (steps × channels) */
  function buildSpikeStimulus({ inputName, channels, unitRows, dt, steps, t0, weight }) {
    const s = nwb.session.value;
    if (!s) throw new SimError('bad-input', t('sim.spikesNeedNwb'));
    const picked = Array.isArray(unitRows)
      ? unitRows.filter((r) => Number.isInteger(r) && r >= 0 && r < s.unitsCount)
      : [];
    if (picked.length === 0) {
      throw new SimError('bad-input', t('sim.spikesNoUnits', { name: inputName }));
    }
    const n = channels;
    if (picked.length > n) {
      throw new SimError('bad-input', t('sim.spikesTooMany', { got: picked.length, n, name: inputName }));
    }
    const t0n = Number(t0);
    if (!Number.isFinite(t0n) || t0n < 0) {
      throw new SimError('bad-input', t('sim.spikesBadT0', { name: inputName }));
    }
    const wn = Number(weight);
    if (!Number.isFinite(wn)) {
      throw new SimError('bad-input', t('sim.spikesBadWeight', { name: inputName }));
    }
    // 通道按选择顺序填入选中单元；不足 n 的通道补空（恒 0）；unitIds 传行号
    // 供分箱函数做长度对账（补空通道记 -1）
    const byUnit = [];
    const unitIds = [];
    for (let c = 0; c < n; c += 1) {
      if (c < picked.length) {
        byUnit.push(s.getSpikeTimes(picked[c]));
        unitIds.push(picked[c]);
      } else {
        byUnit.push(new Float64Array(0));
        unitIds.push(-1);
      }
    }
    const arr = binUnits({
      spikeTimesByUnit: byUnit,
      dt: Number(dt),
      steps: Number(steps),
      t0: t0n,
      unitIds,
    });
    if (wn !== 1) {
      for (let i = 0; i < arr.length; i += 1) arr[i] *= wn;
    }
    return arr;
  }

  return { source, buildSpikeStimulus };
}
