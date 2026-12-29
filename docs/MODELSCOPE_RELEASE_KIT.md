# Cool Breeze — ModelScope 创空间 & `BreezeBench-v2` 数据集发布操作手册（Release Kit）

> 本手册配合你已建好的 **ModelScope Studio（魔搭创空间）** 与 **ModelScope Dataset** 使用，提供一步到位的推送命令、部署检查清单，以及上线后的 **GitHub ↔ 魔搭双向互链** 替换清单。

---

## 1. 魔搭创空间（ModelScope Studio）一键部署清单

### 1.1 创空间运行规格建议（已实测跑通）
- **SDK 类型**：必须选 **Docker SDK**（`README.md` 顶部声明 `deployspec: entry_file: Dockerfile`，根目录自带 [Dockerfile](../Dockerfile)）；注意**不要选 Gradio 模式**，否则魔搭网关会劫持 `/` 并下发 Gradio 壳导致页面停在“加载中”。
- **算力规格**：**免费 CPU 实例（0 GPU）即可流畅运行**（默认 `COOL_BREEZE_MODE=demo_replay`，纯 CPU 零显存，单进程支持多访客 Cookie + Header 双轨隔离）。
- **默认端口**：`7860`（[app.py](../app.py) 监听 `0.0.0.0:7860` 并自动启用反代头与 `.ms.show` WebSocket 放行）。
- **可选魔搭免费 `API-Inference` 真 Qwen 开关（`v0.5.2` 新增）**：
  - 默认始终使用零费用确定性仿真演示抢占；
  - 若希望访客一键直连魔搭免费真 `Qwen` 对话，只需在魔搭创空间 **「设置 → 环境变量 / 密钥」** 中配置 `MODELSCOPE_API_KEY`（可选配 `COOL_BREEZE_API_INFERENCE_MODEL=Qwen/Qwen3-8B` 与 `COOL_BREEZE_API_INFERENCE_MAX_CALLS=40`）；
  - 未配置服务端密钥时，访客亦可在看板点击 `✨ 魔搭真 Qwen` 临时填入自己的魔搭访问令牌（仅存当前会话内存，切回仿真或刷新即清除，绝不落盘、绝不回传）。
- **安全边界**：公开创空间强制 `allow_local_captures=False`，绝不访问任何本地采集目录，且 `.gitignore` 已确保 `data/captures/` 与 `data/*.db` 永不入库。

### 1.2 创空间自带的在线体验亮点（v0.5.2 已就绪）
- **全部 7 大 `BreezeBench-v2` 场景 + 四模态演示集**：下拉菜单直接内置 `S1`–`S5`、**`S6_multimodal_chat_rules`**（回放中自动触发自然语言动态规则并实时刷新规则抽屉）、**`S7_adversarial_hard_cases`** 与 **`multimodal_demo_v1`**。
- **现场消融开关**：一键切换「流式抢占（B3 vs B2a）」与「L1 语义过滤（B3 vs B2b）」。
- **交互式 P0 Chat + 自然语言改规则**：支持实时提问（严格接地当前状态）与自然语言增删静音/关注/VIP 规则 + 一键撤销。

### 1.3 推送代码至你的魔搭创空间（PowerShell 命令模板）

仓库已绑定你的魔搭创空间 `star1794/Coolbrezze`：

```powershell
# 在 d:\魔搭\cool-breeze 目录下执行
# 1. 添加魔搭创空间远端（首次配置）
git remote add modelscope https://www.modelscope.cn/studios/star1794/Coolbrezze.git

# 2. 先确认不包含任何隐私数据（data/captures 与 *.db 不得出现在 git ls-files 中）
git ls-files data/

# 3. 推送主分支到 GitHub 与 魔搭创空间（魔搭默认分支为 master）
git push origin main
git push modelscope studio-deploy:master
```

### 1.4 创空间上线后 60 秒验收清单

- [ ] 打开创空间 URL，页面在 3 秒内无外部 CDN 报错完整渲染；
- [ ] 点击 `GET /api/state` 或查看下拉菜单，确认包含 **`S6_multimodal_chat_rules`**、**`S7_adversarial_hard_cases`** 和 **`multimodal_demo_v1`**；
- [ ] 启动 `S3_fg_bg_preemption`（`10x`），在运行中发送一条 P0 Chat，确认甘特图出现 `PREEMPTED` 与蓝色 `P0` 切入；
- [ ] 在 Chat 输入 `静默 #marketing-bot 30分钟`，确认右侧规则抽屉立即新增规则且点击「撤销」生效；
- [ ] 切换至 `S6_multimodal_chat_rules` 启动回放，确认活动日志中依次出现 `device_telemetry`、`audio_voice`、`camera_vision` 四模态事件与自动规则更新；
- [ ] 点击顶部 `✨ 魔搭真 Qwen` 按钮：确认默认处于零费用仿真（`active=false`），展开抽屉填写魔搭 Access Token（或已配置服务端 `MODELSCOPE_API_KEY` 时一键切换）后发送 P0 提问可正常对话真 Qwen，点击「切回零费用仿真」即刻恢复仿真并清零会话令牌。

---

## 2. 魔搭数据集（ModelScope Dataset：`BreezeBench-v2`）发布指南

我们已在 [datasets/breezebench_v2/README.md](../datasets/breezebench_v2/README.md) 预置了符合魔搭数据集规范的完整 **Dataset Card（含 YAML Frontmatter、场景清单、Schema 说明与评测基准表）**。

只需在魔搭社区新建公开数据集（推荐命名 `BreezeBench-v2`），然后将 `datasets/breezebench_v2/` 目录内全部文件（`README.md` + `S1`–`S7` `.jsonl` + `.feedback.json`）上传或推送即可：

```powershell
# 示例：将 datasets/breezebench_v2 推送至新建的魔搭数据集仓库
git clone https://www.modelscope.cn/datasets/star1794/BreezeBench-v2.git ..\breezebench-v2-ms
Copy-Item -Path d:\魔搭\cool-breeze\datasets\breezebench_v2\* -Destination ..\breezebench-v2-ms\ -Force
cd ..\breezebench-v2-ms
git add -A
git commit -m "release: BreezeBench-v2 (S1-S7 stress traces, multimodal+Chat rules, adversarial failure set)"
git push origin master
```

---

## 3. GitHub ↔ 魔搭社区 双向互链替换清单

魔搭创空间链接（`https://modelscope.cn/studios/star1794/Coolbrezze`）**已完成 4 处全量互链**；待 `BreezeBench-v2` 数据集页面在魔搭社区公开后，只需把以下 4 处数据集 URL 补入并做一次小 commit，即可完成 AIHT2027 要求的“代码仓库 + 创空间 + 数据集”三端双向互链：

| 文件 | 互链状态与待补充位置 |
| :--- | :--- |
| [README.md](../README.md) | 创空间已互链；顶部引用栏补充 `> **魔搭开源数据集**: https://modelscope.cn/datasets/star1794/BreezeBench-v2` |
| [docs/PROPOSAL_AIHT2027_5_1.md](PROPOSAL_AIHT2027_5_1.md) | 创空间已互链；第 4 行追加 `· **Dataset**: https://modelscope.cn/datasets/star1794/BreezeBench-v2` |
| [docs/REGISTRATION_KIT.md](REGISTRATION_KIT.md) | 创空间已互链；第 1 节「魔搭数据集」确认最终公开 URL |
| [datasets/breezebench_v2/README.md](../datasets/breezebench_v2/README.md) | GitHub 与魔搭创空间均已互链，上传后立即可用 |

---

## 4. 魔搭创空间展示页简介（可直接复制粘贴至创空间描述栏）

```markdown
### Cool Breeze（清风）— 低并发本地模型下的事件驱动 Personal Agent 实时抢占看板

**ModelScope AIHT2027 Track 5.1 参赛开源项目（Apache-2.0）**

- **一键体验**：选择 `S3_fg_bg_preemption` 启动回放，并在后台推理正忙时发送**左侧 P0 对话**，实时观测右侧单槽位流式抢占甘特切点；
- **四模态 + 自然语言改规则**：选择 `S6_multimodal_chat_rules` 或 `multimodal_demo_v1`，在对话中输入“静默 #marketing-bot 30分钟”或“重点关注 支付网关”，观察规则即刻在 L0/L1 零 Token 生效与一键撤销；
- **核心量化成果**：原版 `BreezeBench-v1 (S1–S5)` **Token -81.8%（≥80% 达标）**、`F1 = 1.00`、`FIR = 0.0%`；`BreezeBench-v2 (S1–S7)` **Token -84.0%**；Core Ultra 5 225H 真机 **Intel AI Boost NPU + Arc 130T `Qwen3-4B`** 将 `S7` 对抗集 F1 从 `0.44` 翻倍至 **`0.89`**（`P=1.00`, 0 iGPU 争抢），单槽位 `P0` 排队 **`10,498 ms → 3.0 ms`**。
- **GitHub 源码**：https://github.com/yisisanqidadi-png/cool-breeze
- **魔搭创空间**：https://modelscope.cn/studios/star1794/Coolbrezze
```
