/**
 * labelStore 单元测试（B3）：src/nwb/labelStore.js 是零依赖纯 JS，直接裸 import
 * （design-tech §1.1：模块不装 Vue 环境也要能 import）。
 * 覆盖任务书六类：打标 / 清除 / 撤销 / 重做 / 上限 200 / 越界 id，
 * 外加不可变快照、no-op 不产生版本、reset 清历史（换文件）、订阅退订。
 */

import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { createLabelStore, LABEL_VALUES } from '../src/nwb/labelStore.js';

describe('labelStore 打标', () => {
  it('apply 写入标签，get/snapshot/labeledCount 一致', () => {
    const s = createLabelStore({}, { n: 10 });
    s.apply([2], 'good');
    assert.equal(s.get(2), 'good');
    assert.equal(s.get(3), undefined); // 未打标的行没有键
    assert.equal(s.labeledCount(), 1);
    assert.deepEqual(s.snapshot(), { 2: 'good' });
  });

  it('apply 批量与重复行号去重', () => {
    const s = createLabelStore({}, { n: 10 });
    s.apply([1, 2, 2, 3], 'mua');
    assert.deepEqual(s.snapshot(), { 1: 'mua', 2: 'mua', 3: 'mua' });
    assert.equal(s.labeledCount(), 3);
  });

  it('再次 apply 同一行覆盖旧标签', () => {
    const s = createLabelStore({}, { n: 10 });
    s.apply([4], 'good');
    s.apply([4], 'noise');
    assert.equal(s.get(4), 'noise');
    assert.equal(s.labeledCount(), 1);
  });

  it('未知标签值拒绝（不产生历史）', () => {
    const s = createLabelStore({}, { n: 10 });
    assert.throws(() => s.apply([0], 'bad'), /未知标签/);
    assert.equal(s.canUndo(), false);
    assert.deepEqual(LABEL_VALUES, ['good', 'mua', 'noise']);
  });

  it('no-op（标签没变）不产生历史版本', () => {
    const s = createLabelStore({}, { n: 10 });
    const snap = s.snapshot();
    const again = s.apply([1], 'good'); // 同值重打：当前没这个标签？没有——快照为空，这是真提交
    assert.notEqual(again, snap);
    const snap2 = s.snapshot();
    const noop = s.apply([1], 'good'); // 同值重打：无变化
    assert.equal(noop, snap2); // 引用不变
    s.undo();
    assert.equal(s.canUndo(), false); // 历史里只有那一次真提交
  });

  it('counts 统计 good/mua/noise/unlabeled', () => {
    const s = createLabelStore({}, { n: 6 });
    s.apply([0, 1], 'good');
    s.apply([2], 'mua');
    s.apply([3], 'noise');
    assert.deepEqual(s.counts(), { good: 2, mua: 1, noise: 1, unlabeled: 2 });
  });
});

describe('labelStore 清除', () => {
  it('clearMany 移除标签，counts 归零', () => {
    const s = createLabelStore({}, { n: 5 });
    s.apply([1, 2], 'good');
    s.clearMany([1, 2]);
    assert.equal(s.labeledCount(), 0);
    assert.deepEqual(s.counts(), { good: 0, mua: 0, noise: 0, unlabeled: 5 });
  });

  it('clearMany 只清除点名的行', () => {
    const s = createLabelStore({}, { n: 5 });
    s.apply([1, 2], 'mua');
    s.clearMany([1]);
    assert.equal(s.get(1), undefined);
    assert.equal(s.get(2), 'mua');
  });

  it('清除没标签的行 = no-op，不产生历史', () => {
    const s = createLabelStore({}, { n: 5 });
    const snap = s.snapshot();
    assert.equal(s.clearMany([0, 1]), snap);
    assert.equal(s.canUndo(), false);
  });
});

describe('labelStore 撤销/重做', () => {
  it('undo/redo 逐步回退与前进', () => {
    const s = createLabelStore({}, { n: 10 });
    s.apply([0], 'good'); // S1
    s.apply([1], 'mua'); // S2
    assert.deepEqual(s.snapshot(), { 0: 'good', 1: 'mua' });
    const s1 = s.undo(); // 退一步，返回的快照 = 只打了 good 的版本
    assert.equal(s1, s.snapshot());
    assert.deepEqual(s1, { 0: 'good' }); // 退到只打了 good
    assert.equal(s.canUndo(), true);
    assert.equal(s.canRedo(), true);
    const s2 = s.undo();
    assert.deepEqual(s2, {}); // 退到初始
    assert.equal(s.canUndo(), false);
    assert.equal(s.canRedo(), true);
    assert.deepEqual(s.redo(), s1 && { 0: 'good' });
    assert.deepEqual(s.snapshot(), { 0: 'good' });
    assert.deepEqual(s.redo(), { 0: 'good', 1: 'mua' });
    assert.equal(s.canRedo(), false);
  });

  it('undo/redo 返回的快照与 snapshot() 一致', () => {
    const s = createLabelStore({}, { n: 10 });
    s.apply([0], 'good');
    const back = s.undo();
    assert.equal(back, s.snapshot());
    const fwd = s.redo();
    assert.equal(fwd, s.snapshot());
  });

  it('undo 到头返回 null，redo 到头返回 null', () => {
    const s = createLabelStore({}, { n: 5 });
    assert.equal(s.undo(), null); // 空历史：undo 到头
    s.apply([0], 'noise');
    assert.deepEqual(s.undo(), {}); // 正常退一步
    assert.equal(s.undo(), null); // 再退：到头
    assert.deepEqual(s.redo(), { 0: 'noise' }); // 先 redo 回来
    assert.equal(s.redo(), null); // 再 redo：到头
  });

  it('新提交清空 redo 分支（对齐 createHistory）', () => {
    const s = createLabelStore({}, { n: 5 });
    s.apply([0], 'good');
    s.apply([1], 'good');
    s.undo(); // 回到 S1，redo 可用
    s.apply([2], 'noise'); // 前进：redo 分支作废
    assert.equal(s.canRedo(), false);
    assert.deepEqual(s.snapshot(), { 0: 'good', 2: 'noise' });
  });

  it('历史标注是结构化 data.act.* 文案（菜单显示用）', () => {
    const s = createLabelStore({}, { n: 5 });
    s.apply([0, 1], 'good');
    s.apply([2], 'mua');
    s.clearMany([2]);
    assert.deepEqual(s.lastLabel(), { code: 'data.act.clear', params: { n: 1 } });
    s.undo(); // 撤销清除
    assert.deepEqual(s.nextRedoLabel(), { code: 'data.act.clear', params: { n: 1 } });
    assert.deepEqual(s.lastLabel(), { code: 'data.act.label', params: { n: 1, label: 'mua' } });
    s.undo();
    assert.deepEqual(s.nextRedoLabel(), { code: 'data.act.label', params: { n: 1, label: 'mua' } });
  });
});

describe('labelStore 上限 200（超限丢最旧）', () => {
  it('超过 200 条后最早的状态被丢弃', () => {
    const s = createLabelStore({}, { n: 1000 });
    for (let r = 0; r < 205; r += 1) {
      s.apply([r], 'good'); // 205 次提交，S_k = 行 0..k-1 有标签
    }
    assert.deepEqual(s.snapshot(), Object.fromEntries(Array.from({ length: 205 }, (_, i) => [i, 'good'])));
    // 退 200 步到达 S5：行 0..4 有标签——S0..S4 已被丢弃
    for (let i = 0; i < 200; i += 1) s.undo();
    assert.equal(s.canUndo(), false);
    assert.deepEqual(s.snapshot(), Object.fromEntries(Array.from({ length: 5 }, (_, i) => [i, 'good'])));
    // redo 200 步回到 S205
    for (let i = 0; i < 200; i += 1) s.redo();
    assert.equal(s.canRedo(), false);
    assert.equal(s.labeledCount(), 205);
  });

  it('上限恰好 200 条时不丢历史', () => {
    const s = createLabelStore({}, { n: 300 });
    for (let r = 0; r < 200; r += 1) s.apply([r], 'mua');
    for (let i = 0; i < 200; i += 1) s.undo();
    assert.deepEqual(s.snapshot(), {}); // 能一直退到初始空状态
  });

  it('自定义 limit 生效', () => {
    const s = createLabelStore({}, { n: 100, limit: 3 });
    for (let r = 0; r < 5; r += 1) s.apply([r], 'good');
    for (let i = 0; i < 3; i += 1) s.undo();
    assert.equal(s.canUndo(), false);
    assert.deepEqual(s.snapshot(), { 0: 'good', 1: 'good' }); // 只剩 3 条历史
  });
});

describe('labelStore 越界 id', () => {
  it('n 设定时：越界 apply/clearMany/get 都抛 RangeError', () => {
    const s = createLabelStore({}, { n: 3 });
    assert.throws(() => s.apply([3], 'good'), RangeError);
    assert.throws(() => s.apply([-1], 'good'), RangeError);
    assert.throws(() => s.clearMany([10]), RangeError);
    assert.throws(() => s.get(99), RangeError);
  });

  it('批量里混入越界 id：整批拒绝，不产生半提交（原子性）', () => {
    const s = createLabelStore({}, { n: 3 });
    assert.throws(() => s.apply([1, 5], 'good'), RangeError);
    assert.deepEqual(s.snapshot(), {});
    assert.equal(s.canUndo(), false);
  });

  it('n 未设（null）：只拒负数与非法值', () => {
    const s = createLabelStore({}, { n: null });
    s.apply([1000], 'good'); // 大行号合法（上界未知）
    assert.equal(s.get(1000), 'good');
    assert.throws(() => s.apply([-2], 'good'), RangeError);
    assert.throws(() => s.apply(['x'], 'good'), RangeError);
    assert.equal(s.counts().unlabeled, null);
  });

  it('非整数行号拒绝', () => {
    const s = createLabelStore({}, { n: 3 });
    assert.throws(() => s.apply([1.5], 'good'), RangeError);
  });
});

describe('labelStore reset / subscribe / 不可变', () => {
  it('reset 清空历史与标签（换文件场景）', () => {
    const s = createLabelStore({}, { n: 5 });
    s.apply([0], 'good');
    s.apply([1], 'mua');
    s.reset();
    assert.deepEqual(s.snapshot(), {});
    assert.equal(s.canUndo(), false);
    assert.equal(s.canRedo(), false);
    s.apply([2], 'noise');
    assert.equal(s.get(2), 'noise');
  });

  it('subscribe 收到每次变化的新快照，退订后不再收', () => {
    const s = createLabelStore({}, { n: 5 });
    const seen = [];
    const off = s.subscribe((snap) => seen.push(snap));
    s.apply([0], 'good');
    s.undo();
    off();
    s.apply([1], 'mua'); // 已退订，不应记录
    assert.equal(seen.length, 2);
    assert.deepEqual(seen[0], { 0: 'good' });
    assert.deepEqual(seen[1], {});
  });

  it('快照冻结：外部改不动历史（P60 独立定义断言）', () => {
    const s = createLabelStore({}, { n: 5 });
    const snap = s.apply([0], 'good');
    assert.equal(Object.isFrozen(snap), true);
    assert.throws(() => {
      'use strict';
      snap[9] = 'mua'; // 严格模式下写入冻结对象抛 TypeError
    }, TypeError);
    assert.deepEqual(s.snapshot(), { 0: 'good' });
  });

  it('undo/redo 也通知订阅者', () => {
    const s = createLabelStore({}, { n: 5 });
    let calls = 0;
    s.subscribe(() => {
      calls += 1;
    });
    s.apply([0], 'good');
    s.undo();
    s.redo();
    s.reset();
    assert.equal(calls, 4);
  });
});
