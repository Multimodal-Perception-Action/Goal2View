# VLFM 与 BeliefMapNav 原流程的两集评测

106 上的 `native_eval.py` 从 HSSD 和 MP3D 的原始冻结清单载入原场景、起点和目标类别。策略只接收在线 RGB、深度、GPS、罗盘、朝向和目标类别。Habitat 评分器独立保管官方视点与实走位置。结果沿用原 0.1 m 视点成功距离、主动停止和 500 步限制。SPL 无定义的 HSSD 任务记录为 `null`，汇总时单列分母。

## VLFM

作者的 `HabitatITMPolicyV2` 构建障碍图和语言价值图，决定探索边界、物体位置、PointNav 动作和停车。本次适配负责向策略传感、传动作给 Habitat、保存记录和调用原评分。HSSD 六类名称显式映射到作者的六类接口。Habitat 运行时为原评分使用的 0.2.5，作者安装说明使用 0.2.4。

- `input-audit/{hssd,mp3d}/场景/任务.json` 逐条保留小样本的真实初始观测形状、起点校验和目标类别。每个数据集 12 条。此处只记录输入验收。
- `components/local-one-frame.json` 记录 GroundingDINO、YOLOv7、MobileSAM 在同一张冻结 HSSD 实帧上的本机服务响应，以及官方 PointNav 加载情况。文件只含输入哈希和响应摘要。
- `status/dependencies.json` 跟踪四个作者本地服务及两个大权重。其余运行时依赖安装在本次独立目录。
- `episodes/{hssd,mp3d}/场景/任务.json` 保存实际执行动作、位置、步数、停车和 SR、SPL。各集通过自己的 12 条后再评测冻结全量 1,248 或 2,195 条。
- `results/{hssd,mp3d}-{pilot,full}.json` 只在逐条核验数量、键和动作后写出。进度可读 `status/{hssd,mp3d}.json`。
- `manifest.json` 保存冻结输入、作者源码和权重的校验信息。

## BeliefMapNav

`status/belief-local-only.json` 记录作者提交和源码中必经或条件触发的 GPT-4o 调用点，包含传入编码图像的实例确认。本次只允许本地流程，故保持外部图像请求为零。BeliefMapNav 在该约束下没有导航成绩。其它方法可独立继续。

两个实验的实帧处理服务均绑定回环地址，原项目中旧结果不参与这组独立导航计分。
