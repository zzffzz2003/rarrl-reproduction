"""Turn 3D cue measurements (code3d_seg/measure_cues.py -> cues.jsonl) into kitchen_cues.json for
breakfast3d.py, and check the alignment:

  1. natural cues per (kitchen, dish/segment) from the clean level-0 episodes (first try of each segment);
  2. hazard check: on which segments each placed hazard changed the cues (it must show somewhere);
  3. vector check: replay every clean 3D episode in breakfast3d and compare the 42 features segment by
     segment (budget 40, level 0 throughout, as in the measurement).

    python build_kitchen_cues.py ../align3d/cues.jsonl
"""

import collections
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KEYS = ("holding", "content", "is_on", "crowd", "closed", "dirty", "candidates")


def main(path):
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    seg_rows = [r for r in rows if r["tag"] in ("clean", "hazard")]
    summaries = [r for r in rows if r["tag"].endswith("_summary")]
    clean_ok = {(r["scene"], r["dish"]) for r in summaries if r["tag"] == "clean_summary" and r["success"]}

    # 1. natural cues
    kitchens = collections.defaultdict(dict)
    for r in seg_rows:
        if r["tag"] == "clean" and r["try"] == 1 and (r["scene"], r["dish"]) in clean_ok:
            kitchens[r["scene"]][f"{r['dish']}/{r['segment']}"] = {k: r["cues"][k] for k in KEYS}
    out = {"source": str(path), "note": "level-0 cues at the start of each segment, clean default layouts",
           "kitchens": {str(k): v for k, v in sorted(kitchens.items())}}
    (HERE / "kitchen_cues.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    n_ep = sum(1 for r in summaries if r["tag"] == "clean_summary")
    print(f"clean episodes {n_ep}, succeeded {len(clean_ok)}; kitchens {len(kitchens)}")
    by_seg = collections.defaultdict(list)
    for k, segs in kitchens.items():
        for key, c in segs.items():
            by_seg[key].append(c)
    print(f"\n{'dish/segment':34s} {'n':>3s} " + " ".join(f"{k:>9s}" for k in KEYS))
    for key in sorted(by_seg):
        cs = by_seg[key]
        print(f"{key:34s} {len(cs):3d} " + " ".join(f"{np.mean([float(c[k]) for c in cs]):9.2f}" for k in KEYS))
    crowd = [c["crowd"] for cs in by_seg.values() for c in cs if c["crowd"] > 0]
    if crowd:
        print(f"\ncrowd > 0 on {len(crowd)} segment starts; quantiles 10/50/90%: "
              f"{np.quantile(crowd, [.1, .5, .9]).round(2).tolist()}, saturated (=1): {np.mean(np.array(crowd) >= 1):.0%}")

    # 2. hazard cues
    clean_cue = {(r["scene"], r["dish"], r["segment"]): r["cues"] for r in seg_rows if r["tag"] == "clean" and r["try"] == 1}
    shown = collections.defaultdict(collections.Counter)
    placed = collections.Counter()
    for r in summaries:
        if r["tag"] == "hazard_summary":
            for h, ok in r["hazards"].items():
                placed[(h, ok)] += 1
    for r in seg_rows:
        if r["tag"] != "hazard" or r["try"] != 1:
            continue
        base = clean_cue.get((r["scene"], r["dish"], r["segment"]))
        if base is None:
            continue
        for h, ok in r["hazards"].items():
            if not ok:
                continue
            diff = [k for k in KEYS if r["cues"][k] != base[k]]
            shown[h][(r["segment"], ",".join(diff) or "-")] += 1
    print("\nhazard placed (ok/failed):", dict(placed))
    for h, c in shown.items():
        print(f"  {h:22s} " + "; ".join(f"{seg}: {d} x{n}" for (seg, d), n in sorted(c.items())))
    lvl0 = collections.Counter((list(r["hazards"])[0], "success" if r["success"] else "fatal" if r["fatal"] else "stuck",
                                ",".join(r["fatal_events"]))
                               for r in summaries if r["tag"] == "hazard_summary" and all(r["hazards"].values()))
    print("level-0 outcome with hazard:")
    for k, n in sorted(lvl0.items()):
        print("  ", n, k)

    # 3. vector check against breakfast3d (reloaded with the new table)
    import importlib
    import breakfast3d as B
    importlib.reload(B)
    eps = collections.defaultdict(list)
    for r in seg_rows:
        if r["tag"] == "clean" and (r["scene"], r["dish"]) in clean_ok:
            eps[(r["scene"], r["dish"])].append(r)
    mism = collections.Counter()
    total = 0
    for (scene, dish), recs in eps.items():
        if any(x["try"] > 1 for x in recs):
            continue
        sc = B.Scenario(0, scene, (dish,), (0,), 40, -1, False, ())
        env = B.Environment([sc], 0)
        env.reset(sc, 1)
        for rec in recs:
            o = env.observe_full()
            d = np.flatnonzero(np.abs(o - np.asarray(rec["obs"], dtype=np.float32)) > 1e-3)
            total += 1
            for j in d:
                mism[next(n for n, s in B.BLOCK_SLICE.items() if s.start <= j < s.stop)] += 1
            # force the same path as 3D: level 0, ok
            env.draws[env.steps] = (.99, .99, 0)
            env.step(0)
    print(f"\nvector check: {total} segment starts compared; mismatching features by block: {dict(mism) or 'none'}")


if __name__ == "__main__":
    main(sys.argv[1])
