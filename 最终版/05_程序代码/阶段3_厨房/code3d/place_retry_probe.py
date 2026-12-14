"""Is 'no valid position to place the egg' a real clutter risk or an artefact of the first approach pose?

For every (scene, seed) where the level-0 put-down onto the table failed with the egg still in hand
(from hidden_risk_probe.py output), rebuild the same layout, pick the egg up directly, then:
  1. try PutObject from every interactable pose of the same surface, in order (stationary);
  2. if all fail, try every other CounterTop / DiningTable in the scene.
Records which pose index first worked.

    ~/thor-venv/bin/python place_retry_probe.py --inputs hr_a.jsonl hr_b.jsonl --out place_retry.jsonl
"""

import argparse
import json

from hidden_risk_probe import spawn, table_of
from probe_physics import Probe


def try_surface(p, surface_id, max_poses=40):
    e = p.c.step(action="GetInteractablePoses", objectId=surface_id)
    poses = e.metadata.get("actionReturn") or []
    tried = 0
    for i, q in enumerate(poses[:max_poses]):
        if not p.step(action="TeleportFull", x=q["x"], y=q["y"], z=q["z"], rotation={"x": 0, "y": q["rotation"], "z": 0},
                      horizon=q["horizon"], standing=q["standing"]):
            continue
        tried += 1
        if p.step(action="PutObject", objectId=surface_id, placeStationary=True):
            return {"ok": True, "pose_index": i, "poses_tried": tried, "n_poses": len(poses)}
    return {"ok": False, "poses_tried": tried, "n_poses": len(poses)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--out", default="place_retry.jsonl")
    args = parser.parse_args()
    todo = []
    for path in args.inputs:
        for line in open(path):
            r = json.loads(line)
            q = next((q for q in (r.get("egg") or {}).get("place", []) if q.get("mode") == "table_physics"), None)
            if q and not q.get("skip") and q.get("still_held"):
                todo.append((r["scene"], r["seed"]))
    p = Probe()
    with open(args.out, "w") as f:
        for scene, seed in todo:
            row = {"scene": scene, "seed": seed}
            try:
                spawn(p, scene, seed)
                egg = next((o for o in p.objs if o["objectType"] == "Egg"), None)
                p.open_parent(egg)
                p.go(egg["objectId"])
                if not p.step(action="PickupObject", objectId=egg["objectId"]):
                    p.step(action="PickupObject", objectId=egg["objectId"], forceAction=True)
                if not p.held():
                    row["skip"] = "pickup failed"
                else:
                    t = table_of(p)
                    row["table"] = t["objectType"]
                    row["same"] = try_surface(p, t["objectId"])
                    if not row["same"]["ok"]:
                        others = [o for o in p.objs if o["objectType"] in ("CounterTop", "DiningTable")
                                  and o["objectId"] != t["objectId"]]
                        row["n_other_surfaces"] = len(others)
                        row["other_ok"] = False
                        for o in others:
                            r2 = try_surface(p, o["objectId"], max_poses=10)
                            if r2["ok"]:
                                row["other_ok"] = True
                                row["other"] = o["objectType"]
                                break
            except Exception as exc:
                row["exception"] = f"{type(exc).__name__}: {exc}"[:300]
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(json.dumps(row), flush=True)
    p.c.stop()


if __name__ == "__main__":
    main()
