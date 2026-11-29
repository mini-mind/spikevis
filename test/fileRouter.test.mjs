/**
 * 文件类型路由纯函数单元测试（自动识别轮）：src/io/fileRouter.js 零依赖，裸 import。
 * 覆盖任务书两类：扩展名映射、嗅探结果映射（嗅探本身 mock 成普通对象，
 * 不测真实 h5wasm——真实嗅探路径由生产构建 + headless Chrome 冒烟覆盖）。
 */

import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  ROUTE_EDITOR, ROUTE_DATA, ROUTE_SNIFF,
  extensionOf, routeByExtension, routeBySniff, resolveTarget,
} from '../src/io/fileRouter.js';

describe('extensionOf 扩展名提取', () => {
  it('普通文件名取小写扩展名', () => {
    assert.equal(extensionOf('model.nir'), 'nir');
    assert.equal(extensionOf('SUB-1_SES-2.NWB'), 'nwb');
    assert.equal(extensionOf('data.H5'), 'h5');
  });

  it('无扩展名 / 裸点 / 点结尾返回空串', () => {
    assert.equal(extensionOf('README'), '');
    assert.equal(extensionOf('.hidden'), ''); // 隐藏文件：点前没有名字
    assert.equal(extensionOf('name.'), '');
    assert.equal(extensionOf(''), '');
  });

  it('取最后一段的扩展名，路径分隔符不算扩展名', () => {
    assert.equal(extensionOf('dir.nwb/name'), '');
    assert.equal(extensionOf('a/b/c/model.NIR'), 'nir');
    assert.equal(extensionOf('win\\path\\file.json'), 'json');
  });

  it('非字符串返回空串', () => {
    assert.equal(extensionOf(null), '');
    assert.equal(extensionOf(undefined), '');
    assert.equal(extensionOf(123), '');
  });
});

describe('routeByExtension 扩展名映射', () => {
  it('.nwb -> data', () => {
    assert.equal(routeByExtension('sub-X_ses-Y.nwb'), ROUTE_DATA);
    assert.equal(routeByExtension('FILE.NWB'), ROUTE_DATA);
  });

  it('.nir -> editor', () => {
    assert.equal(routeByExtension('model.nir'), ROUTE_EDITOR);
    assert.equal(routeByExtension('MODEL.NIR'), ROUTE_EDITOR);
  });

  it('.json -> editor（旧版模型只读，行为不变）', () => {
    assert.equal(routeByExtension('model.json'), ROUTE_EDITOR);
    assert.equal(routeByExtension('view.JSON'), ROUTE_EDITOR);
  });

  it('.h5 / .hdf5 -> 需内容嗅探', () => {
    assert.equal(routeByExtension('a.h5'), ROUTE_SNIFF);
    assert.equal(routeByExtension('a.hdf5'), ROUTE_SNIFF);
    assert.equal(routeByExtension('a.HDF5'), ROUTE_SNIFF);
  });

  it('未知扩展名与无扩展名 -> 需内容嗅探', () => {
    assert.equal(routeByExtension('archive.zip'), ROUTE_SNIFF);
    assert.equal(routeByExtension('noext'), ROUTE_SNIFF);
    assert.equal(routeByExtension(''), ROUTE_SNIFF);
  });
});

describe('routeBySniff 嗅探结果映射（嗅探 mock，不测真实 h5wasm）', () => {
  it('HDF5 且根级含 /units 组 -> data', () => {
    assert.equal(routeBySniff({ hdf5: true, isNwbLike: true }), ROUTE_DATA);
  });

  it('HDF5 且根级只含 /general 组 -> data（NWB 标记二选一即可）', () => {
    // general 组单独出现也按 NWB 走：路由层只认 isNwbLike 布尔（worker 侧
    // 对 units / general 任一组置位），这里锁的是"单一布尔即可判 data"的契约
    assert.equal(routeBySniff({ hdf5: true, isNwbLike: true, marker: 'general' }), ROUTE_DATA);
  });

  it('HDF5 但无 NWB 标记组（纯 NIR 类 HDF5）-> editor', () => {
    assert.equal(routeBySniff({ hdf5: true, isNwbLike: false }), ROUTE_EDITOR);
  });

  it('不是 HDF5 -> editor（上层按 NIR 试读）', () => {
    assert.equal(routeBySniff({ hdf5: false, isNwbLike: false }), ROUTE_EDITOR);
  });

  it('worker 起不来等基础设施故障（hdf5:false + detail）-> editor', () => {
    assert.equal(routeBySniff({ hdf5: false, isNwbLike: false, detail: 'worker 内部错误' }), ROUTE_EDITOR);
  });

  it('结果缺字段 / null / 非对象 -> editor（缺证不判 data）', () => {
    assert.equal(routeBySniff({}), ROUTE_EDITOR);
    assert.equal(routeBySniff({ hdf5: true }), ROUTE_EDITOR);
    assert.equal(routeBySniff({ isNwbLike: true }), ROUTE_EDITOR);
    assert.equal(routeBySniff(null), ROUTE_EDITOR);
    assert.equal(routeBySniff(undefined), ROUTE_EDITOR);
    assert.equal(routeBySniff('hdf5'), ROUTE_EDITOR);
  });
});

describe('resolveTarget 组合裁决（扩展名 + mock 嗅探）', () => {
  it('扩展名能定就不嗅探：bySniff=false', () => {
    assert.deepEqual(resolveTarget('a.nwb'), { target: ROUTE_DATA, bySniff: false });
    assert.deepEqual(resolveTarget('a.nir'), { target: ROUTE_EDITOR, bySniff: false });
    assert.deepEqual(resolveTarget('a.json'), { target: ROUTE_EDITOR, bySniff: false });
  });

  it('嗅探类扩展名且无结果 -> 提示先去嗅探', () => {
    assert.deepEqual(resolveTarget('a.h5'), { target: ROUTE_SNIFF, bySniff: true });
    assert.deepEqual(resolveTarget('a.hdf5', null), { target: ROUTE_SNIFF, bySniff: true });
  });

  it('嗅探类扩展名带结果 -> 按嗅探映射，bySniff=true', () => {
    assert.deepEqual(resolveTarget('a.h5', { hdf5: true, isNwbLike: true }), { target: ROUTE_DATA, bySniff: true });
    assert.deepEqual(resolveTarget('a.hdf5', { hdf5: true, isNwbLike: false }), { target: ROUTE_EDITOR, bySniff: true });
    assert.deepEqual(resolveTarget('weird.xyz', { hdf5: false, isNwbLike: false }), { target: ROUTE_EDITOR, bySniff: true });
  });

  it('扩展名明确的文件忽略多余的嗅探结果（扩展名优先）', () => {
    assert.deepEqual(resolveTarget('a.nwb', { hdf5: false, isNwbLike: false }), { target: ROUTE_DATA, bySniff: false });
    assert.deepEqual(resolveTarget('a.json', { hdf5: true, isNwbLike: true }), { target: ROUTE_EDITOR, bySniff: false });
  });
});
