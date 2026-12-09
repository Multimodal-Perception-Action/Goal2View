# Goal2View

**Goal2View: Planning Reachable Views for Object-Goal Navigation**

Goal2View 在已知的实例标注建筑 Mesh 和多高度 Habitat NavMesh 上，为目标类别生成从起点可达、站定后可看见目标的候选位置。规划时先选最短路，再根据预测视角和额外路程预算决定是否换位。执行受阻时可以精细重试或重新选择站位。早期实验、结果表和仓库沿用 DualStance 名称。

## 第 640 号投稿终稿

| 材料 | 入口 |
| --- | --- |
| 论文 | [英文匿名投稿 PDF](paper/paper_template.pdf) · [完整中文 PDF](paper/Goal2View-zh.pdf) · [LaTeX 源码、插图和编译说明](paper/README.md) |
| 主方法 | [候选与路径跟随](mesh_semantic_nav/experiments/paper-baselines-20261126/final-stop-height-v1/frozen_nav.py) · [取景重选和停滞恢复](mesh_semantic_nav/experiments/paper-baselines-20261126/final-stop-height-v1/frozen_policy.py) · [停车条件与执行入口](mesh_semantic_nav/experiments/paper-baselines-20261126/final-stop-height-v1/run.py) |
| 独立方法与接入实验 | [两种视觉基线的完整评估](mesh_semantic_nav/experiments/paper-baselines-20261126/baselines-2026-full) · [视觉策略接管代码与冻结协议](mesh_semantic_nav/experiments/paper-baselines-20261126/fig5-native) · [额外 HSSD 建筑的冻结评估](mesh_semantic_nav/experiments/paper-baselines-20261126/fresh-evaluation-20261201) |
| 论文结果 | [表 I 的九种独立策略](paper/data/full-summary.csv) · [图 3 的共同成功路程](paper/data/paired-path-lengths.csv) · [图 5 的八种外部策略接入结果](paper/data/fig5-plot-data.csv) |

## 当前主结果

| 冻结任务 | 成功 / 总数 | SR | SPL | SPL 有效任务数 |
| --- | ---: | ---: | ---: | ---: |
| HSSD ObjectNav | 1,159 / 1,248 | 92.87% | 0.7040 | 1,217 |
| MP3D ObjectNav | 1,947 / 2,195 | 88.70% | 0.7055 | 2,195 |

上述成绩对应已知标注几何条件下的到达停车版本。SR 按全部回合计算。SPL 的有效回合要求参考路程有限且为正。旧版本和探索性实验各自沿用其冻结输入与评分规则。

## 复核与运行

[论文目录](paper/README.md)列出了图表对应的数据文件和中英文编译方式。[文件校验清单](paper/SHA256SUMS)可用于核对两份 PDF、论文源码及插图。[实验协议](paper/data/hybrid-protocol.json)记录了接入评估使用的代码版本。复跑导航需按相应数据集及模型的许可准备场景资产和第三方权重。
