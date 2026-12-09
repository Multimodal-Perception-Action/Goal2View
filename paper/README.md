# Goal2View 终稿与实验记录

[英文匿名投稿 PDF](paper_template.pdf) 对应 Overleaf 提交 `96f1b450874b2bac5600c77180164918603f1c7d` 和 RSS 2027 投稿号 640。[中文 PDF](Goal2View-zh.pdf) 是同一版的中文译稿。两份稿件共用五幅插图、参考文献库和排版模板。

在本目录运行 `latexmk -pdf paper_template.tex` 编译英文稿，运行 `latexmk -xelatex Goal2View-zh.tex` 编译中文稿。中文排版可使用 TeX Live 的 Fandol 中文字体。发布的 PDF 和配套排版文件的 SHA-256 见 [SHA256SUMS](SHA256SUMS)。其中列出的五份图稿是终稿实际引用的文件。部分实验绘图记录保留了早期导出图的哈希。

| 论文位置 | 复核入口 | 统计口径 |
| --- | --- | --- |
| 表 I | [独立方法成绩](data/full-summary.csv)、[逐建筑汇总](data/table1-building-totals.csv)、[置信区间计算](data/table1-uncertainty.py) | HSSD 的成功率使用全部 1,248 条任务，SPL 使用初始参考距离有限的 1,217 条。MP3D 的两个指标使用全部 2,195 条任务。 |
| 表 II | [额外 HSSD 建筑的冻结协议](data/additional-hssd-protocol.json)、[逐任务成绩](data/additional-hssd-episodes.csv) | 5 栋额外建筑，135 条任务。 |
| 表 III 与图 4 | [候选几何对照](../mesh_semantic_nav/experiments/paper-baselines-20261126/known-category-factor-v1)、[消融配对结果](data/transfer-ablation-paired-effects.json) | 表 III 的对照共用控制器和候选数上限。图 4 用固定候选池区分恢复和重选的作用。 |
| 图 1 与图 2 | [找桌子的执行记录](data/fig1-method-example.json)、[找沙发的轨迹对照](data/qualitative-trajectories.json) | 图 1 使用 MP3D 运行时任务 182，图 2 使用任务 37。 |
| 图 3 | [逐任务实际路程与 GT 路程](data/episode-path-lengths.csv)、[八种对手配对汇总](data/paired-path-lengths.csv) | 每组只取 Goal2View 与该对手共同成功的任务。柱高为同一批任务上的平均实际路程减平均 GT 最短路程。 |
| 图 5 | [接入结果](data/fig5-plot-data.csv)、[视觉策略逐任务接管结果](data/hybrid-episodes.csv)、[冻结代码哈希](data/hybrid-protocol.json) | 八种外部策略分别在 HSSD 和 MP3D 上评估。16 组中 SR 全部提高，SPL 有 15 组提高。 |

重算表 I 的区间可使用 `python data/table1-uncertainty.py`，需要 NumPy。重跑导航还需 Habitat 0.2.5、对应数据集及其场景资产；视觉基线另需原作者代码及发布权重。各方法的源版本、输入约定和文件哈希见[独立方法协议](data/full-protocol.json)。冻结脚本保留实验服务器的目录结构，迁移环境时需配置相应路径。复查图 5 的执行轨迹还需取得协议中记录的原生动作序列和候选缓存。
