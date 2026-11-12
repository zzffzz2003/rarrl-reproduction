# 机器人什么时候该「想」？——RARRL 复现与 3D 迁移

**EN.520.637 Foundations of Reinforcement Learning（JHU，2026 秋）期末项目**

> *When should a robot think?* We reproduce RARRL, a PPO scheduler that decides when an embodied agent should call an LLM planner, in procedurally generated abstract tasks and transfer it to AI2-THOR with real LLM calls (GPT-6 Luna). This README is in Chinese; the code and result files are self-explanatory.

---

## 1. 参考的论文

**Liu 等，*When Should a Robot Think? Resource-Aware Reasoning via Reinforcement Learning for Embodied Robotic Decision-Making*，arXiv:2603.16673v5。** 链接：<https://arxiv.org/abs/2603.16673>。仓库中的 `2603.16673v5 (1).pdf` 是论文原文。

论文提出 **RARRL**：用 PPO 训练一个高层「调度器」。每到一个决策点，调度器决定是直接让执行器动手（ACT），还是先花时间和 token 请大语言模型规划或验证（THINK），以及投入多少推理预算。论文的主要实验：
- **表 II：**在程序生成的抽象任务（任务分解、结构化导航）上训练 PPO，与从不推理、每步推理、固定间隔、阈值规则比较。RARRL 的成功率接近每步推理，调用次数少得多，并且比阈值规则高约 10 个百分点。
- **表 I：**把调度器冻结后接入 ALFRED / AI2-THOR 3D 环境，推理时真实调用 GPT-4o-mini。
- **表 III、表 IV：**预算突降和消融实验。

## 2. 项目场景与结构

### 场景

一台仓库配送机器人接到「把红盒子送到 3 号区」这样的任务：走到工作区 → 认出目标物体 → 抓取 → 携带到目标区 → 放置。它有两套能力：

- **固定执行器：**动作快，但对指令的理解有限（按关键词匹配），在复杂情况下容易出错；
- **LLM 推理模块：**能读懂指令、规划步骤，但每次调用要等一到几秒，还要消耗 token。

**调度器（本项目训练的对象）**在每个决策点决定：直接执行，还是先调用 LLM、调用到什么程度。目标是在有限的推理预算内，用尽量少的调用完成尽量多的任务。3D 部分沿用论文的做法，使用 ALFRED 的家居取放任务（把杯子放进微波炉、把冰过的番茄放到台面上等），结构与配送场景相同。

### 档位

| 档位 | 抽象环境 | 3D 中的实现（本项目的方案 B，见第 5 节） |
|---|---|---|
| 0 | 直接执行 | 执行器自己做，不调用 LLM |
| 1 | 规划，成本 5–10 单位 | GPT-6 Luna，推理强度 `none` |
| 2 | 规划加验证，成本 11–20 单位 | GPT-6 Luna，推理强度 `low` |

### 仓库结构

| 路径 | 内容 |
|---|---|
| [`11月10日第五版/`](11月10日第五版/) | **抽象环境的主复现**（硬预算）：代码、5 个种子的结果、实验总结。`实验总结报告.docx` 是给新成员看的完整说明，涵盖原理、训练、代码和结果 |
| [`11月11日第六版/`](11月11日第六版/) | **最新的抽象环境代码**：迁移版观测、按 3D 实测校准的配置（`profiles/`）、分阶段推理效果；C2 使用的调度器在 `runs/c2/` |
| [`3D环境/`](3D环境/) | **3D 阶段**：代码（`code/`）、C1、C1b、C1c、C2 的结果与说明、云机器配置记录 |
| `实验规划.docx` | 组内最初的实验规划 |
| `reinforce learning proposal-*.docx/.pdf` | 本组的 proposal |
| `2603.16673v5 (1).pdf`、`forl project description 2026.pdf` 及其他 PDF | 论文原文、课程说明与课程范例材料 |

第一至第四版（逐步调整环境难度和测量方法）只保存在本地，没有放进仓库；它们的演进过程见第 3 节和第五版的 `实验总结报告.docx`。

### 抽象环境（第五、六版的 `simulator.py`）

- **任务分解：**区域图上的配送任务。决策点依次为导航（逐跳）→ 检查候选 → 抓取 → 携带（逐跳）→ 放置。**结构化导航：**只有一段较长的导航。
- **失败模型（论文附录 B）：**推理后的失败率为 p₀ × (1 − η·u(s))。失败分为致命（回合结束）和可重试两种。难走区域、检查、抓取、放置是高风险步；路口看起来不确定，但实际风险低。
- **数据：**全部程序生成。每类任务有 1,000 个训练场景、200 个验证场景、200 个测试场景，每回合最多 50 步。
- **预算：**每回合 50–100 单位，硬约束（付不起某档的最高成本时，屏蔽该档）。
- **调度器：**PPO（纯 NumPy 实现），Actor 和 Critic 各为 3 层 MLP。论文用 256 宽；我们同时报告 64 宽，它在本问题上更稳定。观测按论文的结构拼接：任务状态 oₜ、预算 bₜ、执行历史 hₜ（用池化编码）。
- **理论上限：**由于环境概率全部已知，可以用动态规划（DP）对每个场景精确求出最优策略，作为学习器的上限。

## 3. 实验计划与进展

| 阶段 | 内容 | 状态 | 结果文档 |
|---|---|---|---|
| A / B | 抽象环境复现论文表 II | ✅ 完成（第一至第五版） | `11月10日第五版/第五版实验总结.docx`、`实验总结报告.docx`、`README.md` |
| 迁移版 | 只用 3D 中可观测的特征训练调度器 | ✅ 完成（第六版） | `11月11日第六版/README.md` |
| C1 | 3D 成本校准：Luna 在真实决策点上的准确率、耗时、token | ✅ 完成 | `3D环境/c1_results/C1结果说明.md` |
| C1b | 精确到具体物体；多步任务规划；修复执行器 | ✅ 完成 | `3D环境/c1b_results/C1b结果说明.md` |
| C1c | 设计更难的决策（空间关系、隐含要求、组合任务）；修复布局还原的问题 | ✅ 完成 | `3D环境/c1c_results/C1c结果说明.md` |
| 重新校准 | 按方案 B 和实测数据校准抽象环境，训练迁移版调度器 | ✅ 完成 | `3D环境/c2_results/C2结果说明.md` 第一节 |
| **C2** | **冻结的调度器在 3D 中与规则对比（论文表 I）** | ✅ 完成 | `3D环境/c2_results/C2结果说明.md` |
| 执行器改进 | 清洗、冷藏流程的物理失败压低了成功率上限 | ⬜ 待做 | — |
| C3 | 用 3D 回合继续训练调度器，与冻结版比较（本组提出的研究问题） | ⬜ 待做 | — |
| 消融实验（表 IV） | 去掉预算状态、去掉历史、只用规划器、固定档位 | ⬜ 待做 | — |
| 预算突降（表 III） | 回合中途把剩余预算减半 | ⬜ 待做 | — |
| 预算收紧 | 每回合只够 2–3 次调用，检验学习型策略能否明显胜过规则 | ⬜ 待做 | — |

**抽象环境的演进（第一至第六版）：**
1. **第一版：**失败后可以无限重试，从不推理就有 88% 的成功率，环境太容易，策略之间拉不开差距。
2. **第二版：**引入致命失败，按论文表 II 的量级标定难度。
3. **第三版：**修正测量方法（取概率最大的动作评估、每个场景回放 20 次、训练 1M 步、调整熵系数）。确认 64 宽的网络更稳定。
4. **第四版：**改为区域图导航，观测拆成三部分。难度与表 II 对齐，但成功率无法超过阈值规则。原因是预算是软约束，阈值规则已经贴着成功率上限。
5. **第五版：**加入硬预算，DP 上限的状态也加入剩余预算。**复现了论文的核心结论。**
6. **第六版：**迁移版观测、校准配置、分阶段的推理效果。

## 4. 3D 环境的安装

**软件：**[AI2-THOR](https://ai2thor.allenai.org/) 5.0.0（艾伦人工智能研究所开发、基于 Unity 的家居 3D 仿真器）+ [ALFRED](https://github.com/askforalfred/alfred) 的任务定义 + OpenAI API（`gpt-6-luna`）。

AI2-THOR 需要带 NVIDIA 显卡的 Linux 机器。我们在 Google Cloud 上租了一台：g2-standard-4 + 1 块 NVIDIA L4，Ubuntu 22.04，系统镜像为 `common-cu129-ubuntu-2204-nvidia-580`。完整过程和踩过的坑见 [`3D环境/云机器配置记录.md`](3D环境/云机器配置记录.md)，要点如下：

```bash
# 1) Python 环境与 AI2-THOR（3D 引擎约 2 GB，首次启动时自动下载）
sudo apt-get install -y python3-venv libvulkan1 vulkan-tools
python3 -m venv ~/thor-venv && ~/thor-venv/bin/pip install ai2thor==5.0.0 numpy

# 2) 关键：Google 的深度学习镜像只带了 NVIDIA 的计算驱动，要补装同版本的图形库和 X 驱动
sudo apt-get install -y libnvidia-gl-580-server xserver-xorg-core xserver-xorg-video-nvidia-580-server mesa-utils

# 3) 每次开机后，在 GPU 上启动虚拟显示（无头 CloudRendering 模式在这类镜像上会崩溃）
sudo ~/thor-venv/bin/ai2thor-xorg start
DISPLAY=:0 glxinfo -B | grep renderer      # 应显示 NVIDIA L4

# 4) ALFRED 任务定义（只需要 json 部分，约 36 MB）
sudo apt-get install -y p7zip-full
mkdir -p ~/alfred && cd ~/alfred
curl -L -o json_2.1.0.7z https://ai2-vision-alfred.s3-us-west-2.amazonaws.com/json_2.1.0.7z
7z x json_2.1.0.7z

# 5) OpenAI key：存入只有自己能读的文件，不要写进代码或仓库
read -s -p "OpenAI key: " K && printf 'export OPENAI_API_KEY=%s\n' "$K" > ~/.openai_env && chmod 600 ~/.openai_env && unset K
```

在 Python 中这样启动：`Controller(platform=Linux64, x_display="0", scene="FloorPlan1", width=300, height=300)`。实测每步约 9 毫秒，3D 部分的耗时主要花在 LLM 调用上。

**兼容性说明：**ALFRED 原本基于 AI2-THOR 2.1.0。我们只借用它的任务定义（指令、场景、物体位置、完成条件），不重放专家动作。物体名称在新版中对不上，所以按物体类型对应位置；新版把微波炉、台灯等标为可移动物体，还原布局时需要保留它们，否则会被删除。处理后，验证集中有 383/436 个任务可以还原。

## 5. 主要结果与意义

### 抽象环境：硬预算下复现了论文的核心结论（第五版，种子 100–104，64 宽）

| 策略 | 任务分解 成功率 | 推理次数 | 结构化导航 成功率 | 推理次数 |
|---|---:|---:|---:|---:|
| 从不推理 | 43.6% | 0 | 53.2% | 0 |
| 阈值规则 | 60.9% | 4.6 | 78.0% | 4.4 |
| **PPO** | **70.8 ± 0.5%** | **3.5** | **85.5 ± 0.5%** | **2.6** |
| DP 上限 | 73.9% | 4.3 | 86.2% | 2.4 |
| 论文：RARRL − 阈值规则 | +10.2 | | +9.2 | |
| **本项目：PPO − 阈值规则** | **+9.9** | | **+7.5** | |

**意义：**在推理预算有硬上限时，学习型调度器比手写规则成功率更高，调用也更少。原因是它学会了把预算留给真正危险的步骤。例如在最后的放置步，阈值规则只有 7.6% 的回合还付得起推理（预算已在前面的路口花光），PPO 有 77%。我们还发现，**在软预算下这个优势不存在**（第四版）：阈值规则已经贴着成功率上限。也就是说，「资源感知」只有在资源真正受限时才有价值。

### 3D：Luna 的推理在哪里有用（C1–C1c）

| 决策类型 | 执行器 | Luna none | Luna low |
|---|---:|---:|---:|
| 选物体类型（C1） | 69% | 78% | 78% |
| 选容器类型（C1） | 67% | 87% | 90% |
| 空间关系，例如「离冰箱最近的柜子」（C1c） | 13% | 87% | **100%** |
| ALFRED 原句中的隐含要求，例如 wet sponge（C1b） | 44% | 56% | **75%** |
| 组合任务的规划（C1c） | 23% | 47% | **57%** |
| 判断处理方式，加了任务约定和一个例子（C2 校准） | 84% | 73% | **88%**（冷藏：25% → 85%） |

**意义：**「要不要推理」对单步选择的帮助很大。「推理到什么程度」只在需要比较坐标、读出隐含要求、规划多步时才有用；`high` 及以上档位在所有测试中都没有稳定地超过 `low`。因此我们把档位 2 从论文的「规划 + 验证」改为「规划器多想一点」（方案 B）：在 C1 中验证器没有带来收益，而推理强度有数据支撑。

### 3D：冻结的调度器与规则对比（C2，100 个任务 × 7 种策略）

| 策略 | 成功率 | 调用次数 | token | LLM 耗时 |
|---|---:|---:|---:|---:|
| 从不推理 | 49% | 0 | 0 | 0 秒 |
| 总用档位 1 | 45% | 5.5 | 2175 | 6.2 秒 |
| 总用档位 2 | 57% | 5.4 | 2269 | 7.3 秒 |
| 阈值规则 | 57% | 3.8 | 1345 | 4.4 秒 |
| **冻结 PPO（种子 100 / 101）** | **62% / 57%** | **3.2 / 3.6** | 1325 / 1347 | 4.3 秒 |

**意义：**
1. **在抽象环境中训练的调度器可以迁移到 3D 和真实 LLM：**比从不推理高 13 个百分点（95% 置信区间 [+4, +22]）。它学会了不在无用的阶段推理，token 比「总是推理」少约 40%。
2. **但没有稳定胜过阈值规则**（种子 100 高 5 个百分点，种子 101 持平）。在每回合只有 5 个决策点、关键步一目了然的 3D 设置中，凭经验写的规则本身就接近最优。抽象环境的 DP 也给出了同样的结论。
3. **「想多少」在 3D 中确实重要：**总用档位 2 比总用档位 1 高 12 个百分点（区间 [+4, +20]）。

## 6. 运行方法

**抽象环境**（Python 3.11 及以上，只依赖 NumPy，CPU 即可）：

```bash
cd 11月11日第六版
python -B -m unittest discover -s tests -v                      # 24 项测试
python -B train.py --output runs/my-run --steps 1048576 --seed 100 --width 64 --entropy-coef 0.003
python -B compare.py --run runs/my-run                           # 与规则、DP 精确上限对比
python -B aggregate.py runs/my-run-comparison --output runs/my-summary
# 3D 校准版的迁移调度器：
python -B train.py --output runs/my-c2 --task task_decomposition --profile profiles/c2_profile.json \
    --steps 1048576 --seed 100 --width 64 --entropy-coef 0.003 --observation transfer
```

每个 1M 步的运行（64 宽）约 2–4 分钟；对照脚本中的 DP 精确计算会用多进程并行。

**3D**（在云机器上，代码在 `3D环境/code/`）：

```bash
source ~/.openai_env
python c1_calibrate.py  --alfred ~/alfred/json_2.1.0 --out ~/c1 --limit 40
python c1c_calibrate.py --alfred ~/alfred/json_2.1.0 --part spatial --out ~/c1c
python c2_run.py --alfred ~/alfred/json_2.1.0 --weights ~/c2w --out ~/c2/run_0.jsonl \
    --policies never,always1,always2,threshold,ppo100 --shard 0/3
python c2_summarize.py --runs run_0.jsonl run_1.jsonl run_2.jsonl
```

## 7. 与论文的差异（复现说明）

| 方面 | 论文 | 本项目 |
|---|---|---|
| 抽象环境 | 未公开生成器与参数 | 自行实现区域图环境，参数按表 II 的量级在验证集上标定 |
| 预算 | 训练时用软惩罚，评估时用硬约束 | 训练和评估都用硬约束（否则策略会学到评估时做不到的动作） |
| 档位 2 | 规划器 + 验证器 | 规划器、推理强度 low（方案 B，依据 C1–C1c 的实测） |
| LLM | GPT-4o-mini，temperature 0.2 | GPT-6 Luna。GPT-4o-mini 已被 OpenAI 弃用，2027 年 1 月 14 日下线；Luna 不支持 temperature |
| 3D 模拟器 | AI2-THOR（版本未说明） | AI2-THOR 5.0.0，ALFRED 只借用任务定义 |
| 网络 | 3 层 × 256 | 同时报告 256 宽和 64 宽，64 宽更稳定 |
| 评估 | 未说明取最优动作还是抽样 | 主结果取概率最大的动作，同时报告抽样结果；另有 DP 精确上限 |

## 8. 已知局限

- **抽象环境的参数是我们设定的**，只在量级上对齐论文，不是论文的原始设定。
- **ALFRED 标注有噪声：**例如指令说 salt shaker，标注是 PepperShaker；指令说 knife，标注是 ButterKnife。这是 3D 中各方法正确率的上限之一。
- **执行器的物理执行仍有失败：**清洗、冷藏流程在部分场景中执行不成功，压低了 C2 中所有策略的成功率。
- **样本量：**C2 每种策略 100 个任务，单个比较的置信区间约为 ±5–9 个百分点。
- **费用参考：**3D 阶段的云机器（L4）约每小时 0.7–0.9 美元；本项目的 Luna 调用总计不到 1 美元。

## 9. 成员与分工

（待补充：最终报告需要写明每位成员的贡献。）
