"""Exact DP vs rules on the validation scenarios of a profile, before any training."""
import json, sys
from pathlib import Path
import numpy as np
import simulator
from simulator import scenarios
from oracle import solve
profile = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
simulator.apply_profile(profile)
task = sys.argv[2] if len(sys.argv) > 2 else "task_decomposition"
val = scenarios(task, "validation")
for thr in (.25, .40, .55, .70, .85):
    res = [solve(s, {"fixed": 3, "threshold": thr})[0] for s in val]
    m = lambda name, k: np.mean([r[name][k] for r in res])
    print(f"thr {thr}: threshold {m('threshold','success'):.3f} (ret {m('threshold','discounted_return'):.3f}, cost {m('threshold','reasoning_units'):.1f})"
          f" | dp_return {m('dp_return','success'):.3f} (ret {m('dp_return','discounted_return'):.3f}, cost {m('dp_return','reasoning_units'):.1f})"
          f" | dp_success {m('dp_success','success'):.3f} | never {m('never','success'):.3f} | always {m('always','success'):.3f} | fixed {m('fixed','success'):.3f}")
