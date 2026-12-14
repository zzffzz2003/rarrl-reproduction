"""Inventory of the 30 AI2-THOR kitchens: object types, native state properties, materials.

    ~/thor-venv/bin/python probe_inventory.py --out inventory.json
"""

import argparse
from collections import defaultdict
import json

from ai2thor.controller import Controller
from ai2thor.platform import Linux64

FLAGS = ("pickupable", "receptacle", "moveable", "breakable", "sliceable", "cookable", "toggleable",
         "openable", "dirtyable", "canFillWithLiquid", "canBeUsedUp", "isHeatSource", "isColdSource")
STATES = ("isBroken", "isSliced", "isCooked", "isToggled", "isOpen", "isDirty", "isFilledWithLiquid",
          "isUsedUp", "temperature")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="inventory.json")
    args = parser.parse_args()
    c = Controller(platform=Linux64, x_display="0", width=300, height=300, gridSize=0.25,
                   visibilityDistance=1.5)
    types = defaultdict(lambda: {"scenes": set(), "count": 0, "flags": defaultdict(int),
                                 "materials": defaultdict(int), "parents": defaultdict(int),
                                 "states": defaultdict(lambda: defaultdict(int)), "mass": []})
    keys_seen = set()
    scenes = {}
    for n in range(1, 31):
        scene = f"FloorPlan{n}"
        event = c.reset(scene=scene)
        objs = event.metadata["objects"]
        keys_seen |= set(objs[0].keys())
        scenes[scene] = sorted({o["objectType"] for o in objs})
        for o in objs:
            t = types[o["objectType"]]
            t["scenes"].add(n)
            t["count"] += 1
            for f in FLAGS:
                t["flags"][f] += bool(o.get(f))
            for m in o.get("salientMaterials") or []:
                t["materials"][m] += 1
            for p in o.get("parentReceptacles") or []:
                t["parents"][p.split("|")[0]] += 1
            for s in STATES:
                if s in o:
                    t["states"][s][str(o[s])] += 1
            if o.get("mass") is not None:
                t["mass"].append(o["mass"])
        print(scene, len(objs), flush=True)
    out = {"metadata_keys": sorted(keys_seen), "scenes": scenes, "types": {}}
    for name, t in sorted(types.items()):
        out["types"][name] = {
            "scenes": len(t["scenes"]), "count": t["count"],
            "flags": {f: v for f, v in t["flags"].items() if v},
            "materials": dict(t["materials"]), "parents": dict(t["parents"]),
            "states": {s: dict(v) for s, v in t["states"].items()},
            "mass": [min(t["mass"]), max(t["mass"])] if t["mass"] else None,
        }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    c.stop()


if __name__ == "__main__":
    main()
