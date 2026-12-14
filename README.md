# 机器人什么时候该「想」？——RARRL 复现与 3D 厨房实验

**EN.520.637 Foundations of Reinforcement Learning（JHU，2026 秋）期末项目**

> *When should a robot think?* Calling an LLM planner helps a robot avoid surprises, but every call costs tokens and time, and can introduce new mistakes. We reproduce RARRL, a PPO scheduler that decides when to reason, then redesign the task as a 3D kitchen (AI2-THOR + GPT-6 Luna) where that decision really matters.

**写 Report 或第一次看这个仓库，请直接打开 [`12月14号Report最终版/`](12月14号Report最终版/)**，从里面的 [`Report资料汇总.docx`](12月14号Report最终版/Report资料汇总.docx) 开始。结论、数据、图、代码和参考文献都在这个文件夹里。

---

## 1. 主要结论

1. **不想会出事，处处想也会出错。** 3D 实测中，有真实隐患时，不调用 LLM 的成功率只有 4%，浅推理 92%；没有隐患时正好反过来，不调用 99%，每段都浅推理只有 78%。
2. **在模拟器里，PPO 明显好于最强的手写规则。** 成功率 79.5% 对 73.4%，差 +6.1 个百分点（95% 区间 [+3.9, +8.3]），token 还更少。
3. **在 3D 里，PPO 与最强规则的成功率相当，花费明显更低。** 成功率 72% 对 67%，差距不显著；推理次数少 48%，token 少 25%，这两项都显著。
4. **预算越紧、隐患越多，学出来的调度器越有用。** 预算减半时领先 12.7 个百分点，放宽到 4 倍时只领先 2.9 个。

![不想与想的代价](12月14号Report最终版/04_图/fig03_think_vs_not.png)

![3D 结果](12月14号Report最终版/04_图/fig07_3d_outcomes.png)

## 2. 文件夹说明

| 路径 | 内容 | 什么时候看 |
|---|---|---|
| **[`12月14号Report最终版/`](12月14号Report最终版/)** | **最终版**：运行结果、原始数据、数据总结、图、代码、参考文献，四个阶段都有 | **先看这个** |
| [`11月13号PPT资料/`](11月13号PPT资料/) | 展示用的材料：PPT 规划、图和说明 | 做展示时 |
| [`11月10日第五版/`](11月10日第五版/) | 阶段 1 的完整记录：复现 RARRL 的主实验 | 查阶段 1 的细节 |
| [`11月11日第六版/`](11月11日第六版/) | 阶段 2 用的调度器：观测换成 3D 里能看到的特征，按 3D 实测校准 | 查阶段 2 的训练 |
| [`3D环境/`](3D环境/) | 阶段 2 的 3D 代码和结果（C1、C1b、C1c、C2），云机器配置记录 | 查阶段 2 的 3D 部分 |
| `reinforce learning proposal-*`、`实验规划.docx` | 本组的 proposal 和最初的实验规划 | |
| `2603.16673v5 (1).pdf` 和其他 PDF | 论文原文、课程说明与课程范例材料 | |

第五版、第六版和 `3D环境/` 是较早阶段的原始记录，保留下来是为了能查到每个数字的来源。其中的主要结果已经收进最终版。**数字不一致时，以最终版为准。**

## 3. 四个阶段

| 阶段 | 做了什么 | 结果 |
|---|---|---|
| 0 四阶段配送 | proposal 里的小任务，可以算出精确最优解，用来检验算法 | PPO 离最优解 0.1–0.6 个百分点，表格 Q-learning 离最优解 0.6–1.4 个 |
| 1 复现 RARRL | 按论文重建两个抽象任务，预算是硬上限 | PPO 比阈值规则高 9.9 和 7.5 个百分点（论文 10.2 和 9.2） |
| 2 第一次 3D 测试 | 100 个 ALFRED 取放任务，真实 LLM，冻结的调度器 | PPO 两个种子 62% 和 57%，从不推理 49%，阈值规则 57%：没有稳定胜过规则 |
| 3 厨房任务 | 重新设计：3D 实测 → 校准模拟器 → 训练 → 冻结后放回 3D | 见第 1 节 |

阶段 2 没有拉开差距，是因为每回合只有 5 个决策点，哪一步危险一眼就能看出来，手写规则已经接近最优。所以阶段 3 改做厨房任务：决策点更多，风险随场景变化，预算不够处处推理。

预算突降、消融、紧预算 3D、工具可靠性和 3D 导航等补充实验也已完成，结果在最终版的 `01_程序运行结果/` 里。原计划的「用 3D 回合继续训练调度器」没有做。

## 4. 方法（阶段 3）

- **任务：**5 道菜拆成 18 段操作，每回合做 3–4 道菜，大约 12 段。28 个厨房，19 个用于训练，9 个只用于测试。有 5 种真隐患（例如微波炉里有叉子、锅是脏的）和 3 种看起来像但无害的诱饵。
- **三个档位：**

| 档位 | 做法 | 每次 token | 每次耗时 |
|---|---|---:|---:|
| 0 | 固定脚本，不调用 LLM | 0 | 0 秒 |
| 1 | GPT-6 Luna，low effort，只给相关物体 | 681 | 2.3 秒 |
| 2 | GPT-6 Luna，high effort，给全场物体 | 1,378 | 2.9 秒 |

- **调度器：**PPO，纯 NumPy 实现，Actor 和 Critic 各为 3 层、64 宽的 MLP。每段开始前读 42 维特征，选一个档位；付不起的档位直接屏蔽。
- **奖励：**`1[任务完成] − 0.5·1[本段失败] − 1[致命] − (1 + c)/400`，`c` 是本段花费，单位为 100 token。
- **对照：**从不推理、每段都推理、三种手写规则，以及动态规划（DP）算出的上限。

## 5. 运行方法

抽象环境和模拟器只需要 Python 3.11 以上和 NumPy，用 CPU 即可。

**重新生成全部表格和图**（另需 matplotlib）：

```bash
cd 12月14号Report最终版
python 03_数据总结/make_tables.py
python 04_图/make_figures.py
```

**阶段 1 训练与对比：**

```bash
cd 12月14号Report最终版/05_程序代码/阶段1_抽象环境
python -B -m unittest discover -s tests
python -B train.py --output runs/my-run --steps 1048576 --seed 100 --width 64 --entropy-coef 0.003
python -B compare.py --run runs/my-run
```

**阶段 3 训练**（每次约 7 分钟）：

```bash
cd 12月14号Report最终版/05_程序代码/阶段3_厨房/scheduler2
SCHED_SIM=breakfast3d python -B run.py --output runs/my-kitchen --seed 100
```

**阶段 3 的 3D 评估**在云机器上运行，代码在 `12月14号Report最终版/05_程序代码/阶段3_厨房/code3d_seg/`，说明见其中的 [`说明.md`](12月14号Report最终版/05_程序代码/阶段3_厨房/code3d_seg/说明.md)。

## 6. 3D 环境的安装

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

## 7. 与论文的主要差异

| 方面 | 论文 | 本项目 |
|---|---|---|
| 抽象环境 | 未公开生成器与参数 | 自行实现，参数按论文表 II 的量级标定 |
| 预算 | 训练时软惩罚，评估时硬约束 | 训练和评估都用硬约束 |
| LLM | GPT-4o-mini | GPT-6 Luna |
| 推理的作用 | 假设推理只会降低失败率 | 实测发现，推理在简单步骤上会带来新的错误 |
| 3D 任务 | ALFRED | ALFRED 取放任务，加上自己设计的厨房任务 |

## 8. 局限

- 3D 主实验只有 36 个任务、1 个 PPO 种子，检测不出几个百分点的差别。
- 隐患是人为布置的，种类和频率由我们决定。
- 部分后果（例如金属进微波炉）在 AI2-THOR 里没有原生效果，按场景状态用安全规则判定。
- 危险线索直接从仿真状态读取，没有经过视觉识别。
- PPO 不认识训练中没出现过的线索类型：把热土豆留作新菜时，它比规则低 13.1 个百分点。

## 9. 参考论文

Liu 等，*When Should a Robot Think? Resource-Aware Reasoning via Reinforcement Learning for Embodied Robotic Decision-Making*，[arXiv:2603.16673](https://arxiv.org/abs/2603.16673)。完整参考文献见 [`references.bib`](12月14号Report最终版/06_参考资料/references.bib)。

## 10. 成员与分工

（待补充：最终报告需要写明每位成员的贡献。）
