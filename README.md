# Spike Vis

在浏览器中处理神经数据的开源工具。所有解析均在本地完成，数据不上传。

当前提供两种模式（打开文件时按扩展名自动切换视图）：

- **NWB 数据打标**：查看 NWB 电生理记录的放电光栅（raster），对神经元单元进行人工标注，导出兼容 phy / SpikeInterface 的会话包。
- **NIR 编辑器**：查看与编辑 NIR（神经形态中间表示）模型，支持无损读写。

![数据打标视图：单元列表、放电光栅与标签侧栏](docs/screenshot-nwb.png)

在线使用：https://mini-mind.github.io/spikevis/

English version: [README_EN.md](README_EN.md)

## NWB 数据打标

- 打开本地 NWB 文件（上限 500 MB、2000 个单元，超限明确报错）。
- 放电光栅查看：单元列表与光栅同步滚动，支持时间窗缩放。
- 快捷键标注：`1` = good，`2` = mua，`3` = noise，`0` = 清除；`N` 跳转下一个未标注单元。
- 撤销/重做。
- 导出 phy 兼容会话包（zip，含 10 个文件，可在 phy 或 SpikeInterface 中打开，附单元 id 映射表）。

## NIR 编辑器

- 打开官方 `.nir` 文件，查看网络结构、节点参数与输入输出形状推断。
- 画布编辑：新建节点、连线、断开、重命名、删除，支持撤销重做。
- 通道剪枝：裁剪通道后上下游节点权重自动联动。
- 成组与子图：将多个节点编组，双击进入子图内部编辑。
- 无损读写：保存的 `.nir` 文件与官方 Python 库（nir）逐位兼容。

## 本地运行

依赖 Node 22。

```bash
npm install
npm run dev
```

访问 `http://localhost:5173`。构建与测试：

```bash
npm run build
npm test
```

## 文档

- [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md)：开发规范，包括架构约定、视图路由、校验与导出规则、测试与发布流程。
- 面向使用者的操作说明在应用内"帮助"菜单中。

## 许可证

MIT，见 [LICENSE](LICENSE)。
