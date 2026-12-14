# 机器人推理调度实验

从包含本目录的项目根目录执行命令。实验使用 Python 3.11+。A、B 的 PPO 用 NumPy 实现 masked categorical policy、PPO-Clip、GAE、价值损失、熵奖励、梯度裁剪和 Adam。它与文档中计划使用的 PyTorch 后端有实现差异，配置与实验目标相同。脚本使用 TOML 和 CSV，安装只需现有的 NumPy、SciPy、Matplotlib。

```powershell
python -m pip install -r robot_reasoning/requirements.txt
python -B -m unittest discover -s robot_reasoning/tests -v
```

每次传入一个新输出目录。正式统计只合并同一网格的完成运行。独立进程并发可用 `--workers 2`。运行记录含配置、随机种子、时间、检查点和指标。检查点可用于冻结推理，续训请重新运行该种子。

## A 四阶段配送

```powershell
python -B -m robot_reasoning.cli oracle --output runs/a-oracle-v2
python -B -m robot_reasoning.cli smoke --output runs/a-smoke-v2
python -B -m robot_reasoning.cli pilot --workers 2 --output runs/a-pilot-v2
python -B -m robot_reasoning.cli train-grid --workers 2 --selection runs/a-pilot-v2/selection.json --output runs/a-main
python -B -m robot_reasoning.cli report --runs runs/a-main --baselines runs/a-oracle-v2/baselines.csv --output runs/a-report
```

`oracle` 输出全观测与隐藏观测上限、阈值验证、规则成绩以及 50 万场景交叉校验。`smoke` 默认覆盖 8 个配置。`pilot` 比较 PPO 两个学习率与 Q-learning 两个衰减参数。正式网格默认 40 次运行，每次 131,072 条转移。可用 `--condition cue --variant full --algorithm ppo --seed 100` 限定为一个训练运行。报告保存逐预算、配对差、达标检查点、状态损失和三张图。

## B 论文式抽象任务

```powershell
python -B -m robot_reasoning.cli smoke --config robot_reasoning/configs/b.toml --output runs/b-smoke-v2
python -B -m robot_reasoning.cli pilot --config robot_reasoning/configs/b.toml --output runs/b-pilot
python -B -m robot_reasoning.cli baselines --config robot_reasoning/configs/b.toml --output runs/b-baselines-v2
python -B -m robot_reasoning.cli train-grid --config robot_reasoning/configs/b.toml --workers 2 --output runs/b-main
python -B -m robot_reasoning.cli report --runs runs/b-main --baselines runs/b-baselines-v2/baselines.csv --output runs/b-report
```

同一配置生成互斥的训练、验证和测试模板，基线在验证划分选参数。最终检查点评估相同任务和抽签种子上的正常预算及第 8 个决策点预算突降。正式配置包含完整、无历史、低档位三个变体，共 15 次训练。输出包括每回合明细、资源开销、各预算成功率、消融与突降对照。

## C 取放子集迁移

先用 B 的可迁移观测训练 3 档策略。以下 fixture 直接检查预算、计划及验证分支、动作白名单和评分日志，所有输出均带 `fixture` 标识。

```powershell
python -B -m robot_reasoning.cli train-grid --config robot_reasoning/configs/b.toml --variant transfer --seed 100 --output runs/b-transfer
python -B -m robot_reasoning.cli eval-thor --config robot_reasoning/configs/c.toml --manifest robot_reasoning/data/thor_fixture.jsonl --dry-run --split calibration --output runs/c-fixture-cal
python -B -m robot_reasoning.cli eval-thor --config robot_reasoning/configs/c.toml --manifest robot_reasoning/data/thor_fixture.jsonl --dry-run --weights runs/b-transfer/sequence-transfer-ppo-100-selected/policy-262144.npz --output runs/c-fixture-test
```

真实场景用支持 Unity headless 渲染的 Linux 环境，安装 `robot_reasoning/requirements-thor.txt`。从 [ALFRED](https://github.com/askforalfred/alfred) 获取官方 split JSON 和轨迹 JSON。固定执行器使用 AI2-THOR 物体位置和可见性元数据，成绩属于辅助执行器的取放子集实验。先校验场景复位和固定执行器能走通至少一个任务，再锁定校准与测试任务。

```bash
python -m robot_reasoning.cli prepare-thor --dataset /path/to/json_feat_2.1.0 --split-file /path/to/oct21.json --output runs/c-manifest
python -m robot_reasoning.cli eval-thor --config robot_reasoning/configs/c.toml --manifest runs/c-manifest/thor_manifest.jsonl --split calibration --backend mock --output runs/c-linux-mock
```

导入器接受 `<dataset>/<valid_seen 或 valid_unseen>/<task>/traj_data.json` 或 `<dataset>/<task>/traj_data.json`。每场景选一个简单取放任务，校准与测试场景互斥。任务支持显式 `object_id` 和 `receptacle_id`。若清单只给类型，执行器按稳定顺序选取一个对象，开跑前校对目标和 reset 动作是否和轨迹一致。导入器按新版 AI2-THOR 的初始化字段转换，遇到旧数据复位失败可在清单里明确场景及 `init` 动作。参见 [AI2-THOR 导航接口](https://ai2thor.allenai.org/ithor/documentation/navigation/)。

真实 API 阶段在 shell 中配置 `OPENAI_API_KEY`，将同样命令的 `--backend` 改为 `api`，使用新输出目录。校准完成后切换 `--split test` 并传入冻结检查点。通过 `c.toml` 固定模型、超时和请求上限。默认每回合最多 8 个请求和 2,048 个生成 tokens，输入 tokens 单列。超时不重试，未知生成用量按预留上限扣减。API 只返回候选 ID，实际动作由固定执行器执行。参见 [OpenAI Docs Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)。

校准输出分档及角色的均值、中位数、P95，测试输出每个任务的配对明细、聚合和区间。当前环境已验证的是 fixture 与本地抽象实验。真实运行要用 Linux 场景、轨迹文件和 API 配置验收。
