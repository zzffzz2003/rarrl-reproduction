"""Which multi-area scenes can AI2-THOR 5.0.0 load for navigation, and how large are they?

    ~/thor-venv/bin/python probe_nav_scenes.py --robothor --procthor 5 --out nav_scenes.json
"""

import argparse
import json
import math
import time

from ai2thor.controller import Controller
from ai2thor.platform import Linux64


def summary(c, name, extra=None):
    e = c.step(action="GetReachablePositions")
    pts = e.metadata.get("actionReturn") or []
    xs, zs = [p["x"] for p in pts], [p["z"] for p in pts]
    objs = c.last_event.metadata["objects"]
    a = c.last_event.metadata["agent"]["position"]
    far = max((math.dist((a["x"], a["z"]), (p["x"], p["z"])) for p in pts), default=0)
    # Low-level motion test: walk forward until blocked, count blocked moves in 40 random-ish steps.
    blocked = 0
    for i in range(40):
        ok = c.step(action="MoveAhead" if i % 5 else "RotateRight").metadata["lastActionSuccess"]
        blocked += not ok
    return {"scene": name, "reachable_points": len(pts),
            "extent_m": [round(max(xs) - min(xs), 1), round(max(zs) - min(zs), 1)] if pts else None,
            "farthest_from_start_m": round(far, 1), "objects": len(objs),
            "object_types": len({o["objectType"] for o in objs}), "blocked_moves_of_40": blocked,
            **(extra or {})}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--robothor", action="store_true")
    parser.add_argument("--procthor", type=int, default=0)
    parser.add_argument("--out", default="nav_scenes.json")
    args = parser.parse_args()
    out = []
    c = Controller(platform=Linux64, x_display="0", width=300, height=300, gridSize=0.25,
                   visibilityDistance=1.5)
    if args.robothor:
        for name in ("FloorPlan_Train1_1", "FloorPlan_Train5_3", "FloorPlan_Train12_2", "FloorPlan_Val1_1"):
            try:
                t = time.time()
                c.reset(scene=name)
                out.append(summary(c, name, {"load_s": round(time.time() - t, 1)}))
            except Exception as exc:
                out.append({"scene": name, "error": f"{type(exc).__name__}: {exc}"[:300]})
            print(json.dumps(out[-1]), flush=True)
    if args.procthor:
        try:
            import prior
            t = time.time()
            dataset = prior.load_dataset("procthor-10k")
            print("procthor dataset loaded", round(time.time() - t, 1), "s", flush=True)
            for i in range(args.procthor):
                house = dataset["train"][i]
                try:
                    t = time.time()
                    c.reset(scene=house)
                    rooms = [r.get("roomType") for r in house.get("rooms", [])]
                    doors = len(house.get("doors", []))
                    out.append(summary(c, f"procthor-train-{i}", {"rooms": rooms, "doors": doors,
                                                                  "load_s": round(time.time() - t, 1)}))
                except Exception as exc:
                    out.append({"scene": f"procthor-train-{i}", "error": f"{type(exc).__name__}: {exc}"[:300]})
                print(json.dumps(out[-1]), flush=True)
        except Exception as exc:
            out.append({"procthor": "unavailable", "error": f"{type(exc).__name__}: {exc}"[:300]})
            print(json.dumps(out[-1]), flush=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    c.stop()


if __name__ == "__main__":
    main()
