"""Step 3 comparison on breakfast3d: rules (tuned on validation) vs. the two DP upper bounds, and
optionally trained PPO runs. Writes a markdown table.

    set SCHED_SIM=breakfast3d&& set SCHED_HAZARD=medium&& python -B compare3d.py --output runs3d/compare_medium
        [--ppo runs3d/medium-s100 runs3d/medium-s101 ...] [--replays 10] [--workers 8]
"""

import argparse
import json
import os
from pathlib import Path
import time

os.environ.setdefault("SCHED_SIM", "breakfast3d")
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np  # noqa: E402

import run as R  # noqa: E402
import breakfast3d as B  # noqa: E402
from dp3d import DPPolicy  # noqa: E402

UNIT_TOKENS = B.CAL.get("tokens_per_unit", 100)


def _dp_job(args):
    """One fresh planner per scenario (its memo is dropped afterwards: keeping every scenario's memo
    ran out of memory). Outcome seeds are the same as in R.evaluate, so results are unchanged."""
    split, mode, replays, start, stop = args
    tasks = B.scenarios(split)[start:stop]
    rows = []
    for j, task in enumerate(tasks):
        t = time.time()
        rows += R.evaluate([task], DPPolicy(mode), replays=replays)[0]
        print(f"  dp {mode} {split} worker {start}: scenario {j + 1}/{len(tasks)} done in {time.time() - t:.0f}s",
              flush=True)
    return rows


def run_dp(split, mode, replays, workers, limit=None):
    n = min(len(B.scenarios(split)), limit or 10 ** 9)
    chunks = [(split, mode, replays, a, min(n, a + (n + workers - 1) // workers))
              for a in range(0, n, (n + workers - 1) // workers)]
    if workers == 1:
        return [r for c in chunks for r in _dp_job(c)]
    from multiprocessing import Pool
    with Pool(workers) as pool:
        return [r for part in pool.map(_dp_job, chunks) for r in part]


def load_ppo(path):
    from ppo import ActorCritic as Model  # noqa: PLC0415
    cfg = json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))
    return Model.load(Path(path) / "ppo_weights.npz"), cfg


def line(name, s, ref=None):
    tok = s["reasoning_units"] * UNIT_TOKENS
    per_success = tok / s["success"] if s["success"] else float("nan")
    gap = f"{100 * (s['success'] - ref):+.1f}" if ref is not None else ""
    return (f"| {name} | {100 * s['success']:.1f}% | {100 * s['accident']:.1f}% | {100 * s['stuck']:.1f}% | "
            f"{s['think_steps']:.2f} | {s['hazard_calls']:.2f} | {s['clean_calls']:.2f} | {tok:,.0f} | "
            f"{per_success:,.0f} | {s['return']:+.3f} | {gap} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--replays", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--splits", nargs="+", default=["test", "test_clean"])
    ap.add_argument("--ppo", nargs="*", default=[])
    ap.add_argument("--no-dp", action="store_true")
    ap.add_argument("--n", type=int, default=None, help="only the first n scenarios of each test split")
    a = ap.parse_args()
    t0 = time.time()
    a.output.mkdir(parents=True, exist_ok=True)
    data = {s: B.scenarios(s) for s in B.SPLITS}
    if a.n:
        for s in a.splits:
            data[s] = data[s][:a.n]
    settings, tuning = R.tune(data["validation"])
    R.write_json(a.output / "baseline_settings.json", settings)
    R.write_csv(a.output / "baseline_tuning.csv", tuning)
    policies = R.rule_policies(settings)

    def heuristic(env, obs, draw):
        """Untuned: any visible risk feature -> level 2 (as in compare_all.py)."""
        f = R.features(env)
        risky = (f["content"] or f["on"] or f["closed"] or f["dirty"] or f["candidates"] > 1 or f["crowd"] >= .5)
        return B.fallback(2 if risky else 0, env.remaining_resource)
    policies["heuristic"] = (heuristic, True)
    models = []
    for p in a.ppo:
        try:
            models.append((Path(p).name, *load_ppo(p)))
        except Exception as exc:  # noqa: BLE001
            print("skip", p, exc)
    md = [f"# 对齐版抽象环境对比（隐患频率 {B.HAZARD_LEVEL}，{'实测参数' if not B.CAL.get('placeholder') else '占位参数'}）", "",
          f"{'前 ' + str(a.n) + ' 个场景，' if a.n else ''}每个场景回放 {a.replays} 次。1 单位 = {UNIT_TOKENS} token。组合规则等在验证集上调参：{json.dumps(settings)}", ""]
    summary = {}
    for split in a.splits:
        rows = {}
        for name, (pol, budgeted) in policies.items():
            rows[name] = R.summarize(R.evaluate(data[split], pol, replays=a.replays, budgeted=budgeted)[0])
        for name, model, cfg in models:
            obs = cfg.get("observation", "full")
            rows[f"ppo:{name}"] = R.summarize(R.evaluate(data[split], R.learned_policy(model), replays=a.replays,
                                                         observation=obs)[0])
        if not a.no_dp:
            for mode in ("informed", "clairvoyant"):
                rows[f"dp_{mode}"] = R.summarize(run_dp(split, mode, a.replays, a.workers, a.n))
        ref = rows["dp_informed"]["success"] if "dp_informed" in rows else rows["feature"]["success"]
        md += [f"## {split}", "",
               "| 策略 | 成功率 | 严重事故 | 卡住 | 推理次数 | 其中危险段 | 其中普通段 | 推理 token/回合 | 每次成功的 token | 回报 | "
               + ("比同信息 DP（百分点）" if not a.no_dp else "比组合规则（百分点）") + " |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        names = {"never": "从不推理", "always": "每段都推理（有预算）", "always_unbudgeted": "每段都推理（不限预算）",
                 "step_type": "按步骤类型", "feature": "按危险特征组合", "heuristic": "简单启发式（见特征就推理）", "oracle": "看真实风险的阈值规则（作弊）",
                 "dp_informed": "DP·同信息（上限）", "dp_clairvoyant": "DP·全知（绝对上限）"}
        ppo_rows = [k for k in rows if k.startswith("ppo:")]
        if ppo_rows:
            sr = np.array([rows[k]["success"] for k in ppo_rows])
            rows["ppo_mean"] = {m: float(np.mean([rows[k][m] for k in ppo_rows])) for m in rows[ppo_rows[0]]}
            names["ppo_mean"] = f"PPO（{len(ppo_rows)} 个种子平均，成功率标准差 {100 * sr.std():.1f}）"
        for k, s in rows.items():
            if k.startswith("ppo:"):
                continue
            md.append(line(names.get(k, k), s, ref))
        md.append("")
        summary[split] = rows
    R.write_json(a.output / "summary.json", summary)
    md.append(f"耗时 {time.time() - t0:.0f} 秒。")
    (a.output / "对比.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
