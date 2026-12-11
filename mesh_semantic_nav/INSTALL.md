# 环境、资产与重运行

106 上已安装且经过本轮测试的目录是 `/amax/lijingxuan/glmap-runtime/mesh-semantic-nav-20261112`。重新做小样本时直接使用其 `core-env` 和 `env`，按 `RUNBOOK.md` 启动新作业；不需要重装，更不要修改其他实验环境。

## 锁定内容

- Python 3.11；Isaac Sim 5.1.0.0；Isaac Lab 标签 v2.3.1，提交 `5c2ec81cb17532d32f7922dd7fcaae40d123b71a`。
- PyTorch 2.7.0+cu128；RSL-RL 3.0.1。所有实际 Python 包版本见 `evidence/environment/`，每个作业另有当时的 freeze。
- Lab 的 Python 分发包版本号不等于 Git 发布标签，不要把其 `isaaclab==0.48.0` 误判成另一套实验版本。
- freeze 中的本地 wheel URL 和 editable 路径是 106 上的真实安装记录。迁移机器时须替换路径并保留同一源码提交与版本；该文件不是可直接跨机器使用的一键安装脚本。
- `pip check` 保留了官方 FastAPI/Starlette 元数据冲突。当前导航没有启动该 Web 服务；没有通过删除检测结果掩盖冲突。

## 官方资产

资产根地址为 `https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/`。

| 用途 | 根地址下的相对路径 |
|---|---|
| Jetbot | `Isaac/Robots/NVIDIA/Jetbot/jetbot.usd` |
| 与策略配套的 Go2 | `Isaac/IsaacLab/Robots/Unitree/Go2/go2.usd` |
| Go2 rough 策略 | `Isaac/IsaacLab/PretrainedCheckpoints/rsl_rl/Isaac-Velocity-Rough-Unitree-Go2-v0/checkpoint.pt` |

必须使用 **IsaacLab** 目录内的 Go2，不能用通用 `Isaac/Robots/Unitree/Go2` 资产代替。后者在开发阶段下载过，旧文件保留，但不用于最终控制验收。

策略 SHA256：`f2aa77bf0349c10ec2a00071162e37123d0cf80f3447c3989c17a618e1b24ad2`。根 USD 及其引用层另见 `evidence/assets/`；根文件能下载不等于全部引用层已准备好。

`prefetch_assets.py` 下载并检查两个正确的根 USD；然后在物理 Python 环境运行 `prefetch_usd_layers.py`，递归获取其 USD 引用层。内置 MDL 材质由 Isaac 安装提供。下载失败不能跳过后声称资产齐全。可选下载代理由 `MESHNAV_DOWNLOAD_PROXY` 指定，不在源码写入凭据。

## 安装脚本的角色

`bootstrap_106.py`、`repair_lab_install.py`、`repair_compat.py` 保留本机实际安装与兼容性修复的可审计流程，默认根目录固定为本轮独立目录。它们不是对任意新机器验证过的一键安装器，不要在已有运行中的环境反复执行。

在另一台 Linux 主机部署时，先按 Isaac Lab v2.3.1 官方 Python 安装文档建立独立环境，再核对冻结版本、驱动/图形库与资产。106 的用户目录内额外提供了 GLU/OpenGL 运行库，路径由作业启动器设置；没有修改系统驱动或其他用户的进程。

源码使用 `pip install --no-deps -e <本项目目录>` 注册。核心几何与测试可在独立 CPU 环境运行，不需要启动 Isaac。物理后端必须使用配套 Python 3.11 环境。

## GPT

真实验收使用官方 `gpt-5-2025-08-07`，费用账本路径和授权范围见 `RUNBOOK.md`。复测必须复用原账本，不能通过新建账本绕开 5 美元上限。交付包不含密钥、`.env` 或完整请求目录。

官方安装参考：<https://isaac-sim.github.io/IsaacLab/v2.3.1/source/setup/installation/pip_installation.html>。
