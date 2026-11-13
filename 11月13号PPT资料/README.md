# 11 月 13 号 PPT 资料

做 PPT 需要的程序、数据、图和已有总结，都集中在这个文件夹里。这里放的都是**副本**，原文件仍在 `11月13号菜谱实验第一版/` 和项目根目录，原有的路径引用不受影响。

| 内容 | 位置 |
|---|---|
| **PPT 规划（先看这个）** | `PPT规划.docx` |
| 程序 | `01_程序/` |
| 数据 | `02_数据/` |
| 图（英文，可直接放进 PPT） | `03_图/` |
| 已有的总结和规划 | `04_已有总结/` |

## 01_程序

| 文件夹 | 内容 |
|---|---|
| `scheduler2/` | 抽象环境与训练：`sched_features.py`（两边共用的 42 维特征）、`breakfast3d.py`（对齐版抽象环境）、`run.py` / `ppo.py`（训练与规则基线）、`dp3d.py`（理论上限）、`compare3d.py`（对比）、`calibrate3d.py`（3D 实测 → 参数）、`plot_eval3d.py`（画图）、`sim_vs_3d.py`（仿真与 3D 差距）、`runs3d/*.sh`（批量训练脚本） |
| `code3d_seg/` | 3D 分段版：`strict3d.py`（不兜底的执行器）、`monitor.py`（事故三级判定）、`segments.py`（菜和分段，含新菜）、`segment_env.py`（分段交互）、`obs3d.py`（3D → 42 维观测）、`calib_run.py`（第二步实测）、`eval3d.py`（第四步评估）、`render_scenes.py`（截图脚本，未运行）、`说明.md` |
| `code3d/` | 厨房执行器 v3 与执行器测试 |
| `3D环境_依赖/` | `env3d.py`（执行器 v2）和 `reasoner.py`（调用 Luna），上面的代码依赖它们 |

3D 部分要在装好 AI2-THOR 的云机器上运行，抽象环境部分在本地运行（`set SCHED_SIM=breakfast3d&& python -B run.py ...`）。

## 02_数据

| 位置 | 内容 |
|---|---|
| `3D实测/calib_0.jsonl`、`calib_1.jsonl` | 第二步：每种隐患 × 每个档位的实测，约 340 个回合 |
| `3D实测/cues.jsonl`、`cues_new.jsonl` | 档位 0 下每个厨房、每一段的自然线索（含新菜） |
| `3D评估/eval_*.jsonl`、`evalx_*.jsonl` | 第四步：7 种策略在 3D 中的每个回合，含每一段的档位、结果和 token |
| `3D评估/evalnew_*.jsonl` | 第 10 项：3D 新菜 |
| `3D评估/tasks_medium.json`、`tasks_newdish.json` | 3D 评估用的任务 |
| `3D评估/episode_time.json` | 每回合耗时 |
| `抽象环境/calibration3d.json`、`kitchen_cues.json` | 抽象环境的参数（来自 3D 实测） |
| `抽象环境/all_runs_test_metrics.csv` | **52 次训练的全部测试结果**：主实验、消融、预算扫描、隐患频率、新菜迁移 |
| `抽象环境/compare_*/对比.md` | 规则、PPO 与 DP 上限的对比（中等、低频率） |
| `抽象环境/robust_*/对比.md` | 换隐患频率的迁移 |
| `抽象环境/training_curves/` | 主实验 5 个种子的训练曲线和模型权重 |
| `抽象环境/仿真与3D差距.json` | 仿真预测与 3D 实测的对比 |

## 03_图

| 文件 | 内容 |
|---|---|
| `fig1_episodes_tokens.png` | 每个点是一个 episode：横轴 token，颜色表示结果 |
| `fig2_success_vs_tokens.png` | 每种策略一个点：平均 token 对成功率 |
| `fig3_episode_timeline.png` | 同一个任务，各策略在哪一段推理 |
| `fig4_ppo_reasoning_map.png` | PPO 在 36 个任务里每一段的档位 |
| `fig5_where_reasoning_goes.png` | 真隐患、诱饵、普通段上的推理比例 |
| `fig6_think_vs_not.png` | 不想会出事，乱想也会出错（3D 实测，有隐患 / 无隐患 × 档位） |
| `fig7_when_it_helps.png` | 预算越紧、隐患越多，PPO 的优势越大（抽象环境） |
| `episodes.csv`、`where_reasoning_stats.csv`、`fig6_fig7_data.json` | 上面几张图的数据 |

**截图还没有生成：**脚本 `01_程序/code3d_seg/render_scenes.py` 已经写好，需要开云机器运行。

## 04_已有总结

| 文件 | 内容 |
|---|---|
| `11月13号PPT内容总结.md` | PPT 内容总结：故事线、架构、全部结果、怎么讲 |
| `11月13号实验总结.md` | 11 月 13 号全部实验的完整记录与解析 |
| `实验规划.docx` | 11 月 13 号重新设计的原始方案（调度器观测、四类场景、对照、对比方法） |
| `第二步_3D实测.md`、`对齐说明.md`、`调度器重设计_3D可行性检查.md`、`3D厨房实测与任务规划.md` | 各阶段说明 |
| `第四步_3D对比*.md`、`第十项_3D新菜.md`、`仿真与3D差距.md` | 3D 结果报告 |
| `后续实验规划_新菜_间接指令_台面拥挤.md` | 后续实验规划 |
