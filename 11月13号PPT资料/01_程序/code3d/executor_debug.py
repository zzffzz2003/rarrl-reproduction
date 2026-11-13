"""Diagnose the executor test's main failure types (see executor_test.py results).

  microwave : potato into microwave - does looking up/down (horizon) fix 'no valid positions'?
  salad     : which slice fails to go into the bowl; does a plate work instead; what is in the bowl?
  wash      : mug in sink basin + faucet on - when (if ever) does isDirty flip? is the mug really in the basin?
  stove     : which burners are free; does putting the pan on a free burner work?
  egg       : fried egg 'all steps ok but not cooked' - where is the cracked egg, is the burner hot?

    ~/thor-venv/bin/python executor_debug.py --scenes 1 2 3 4 5 6 7 9 10 --out debug.json
"""

import argparse
import json

from kitchen3d import Kitchen

HORIZONS = (0, 30, 60, -30)


def put_with_horizons(k, rid, max_poses=10):
    for i, pose in enumerate(k._poses(rid)[:max_poses]):
        for h in HORIZONS:
            ok, _ = k._teleport({**pose, "horizon": h})
            if not ok:
                continue
            r = k.obj(rid)
            if r.get("openable") and not r.get("isOpen"):
                k.step(action="OpenObject", objectId=rid)
            ok, err = k.step(action="PutObject", objectId=rid)
            if ok:
                return {"ok": True, "pose": i, "horizon": h}
    return {"ok": False}


def t_microwave(k, s):
    k.reset_scene(s)
    m = k.resolve("Microwave")
    contents = [x.split("|")[0] for x in k.obj(m).get("receptacleObjectIds") or []]
    k.do({"action": "pickup", "object": "Potato"})
    if not k.held():
        return {"skip": "no potato"}
    first = k.put2(m)
    if first[0]:
        return {"contents": contents, "default_ok": True}
    return {"contents": contents, "default_ok": False, "error": first[1][:60], "with_horizons": put_with_horizons(k, m)}


def t_salad(k, s):
    k.reset_scene(s)
    bowl = k.resolve("Bowl")
    out = {"bowl_contents": [x.split("|")[0] for x in k.obj(bowl).get("receptacleObjectIds") or []],
           "bowl_on": [x.split("|")[0] for x in k.parents(bowl)],
           "bowl_size": k.obj(bowl)["axisAlignedBoundingBox"]["size"]}
    k.run([{"action": "pickup", "object": "Knife"}, {"action": "slice", "object": "Tomato"},
           {"action": "slice", "object": "Lettuce"}, {"action": "put", "object": "CounterTop"}])
    for item in ("TomatoSliced", "LettuceSliced"):
        for dest in ("Bowl", "Plate"):
            k.do({"action": "pickup", "object": item})
            if not k.held():
                out[f"{item}->{dest}"] = "pickup failed"
                continue
            size = k.obj(k.held())["axisAlignedBoundingBox"]["size"]
            ok, err = k.put2(k.resolve(dest))
            hz = None if ok else put_with_horizons(k, k.resolve(dest))
            out[f"{item}->{dest}"] = {"ok": ok, "err": err[:50], "horizons": hz,
                                      "item_size": {a: round(v, 3) for a, v in size.items()}}
            if k.held():
                k.put2(k.resolve("CounterTop"))
    return out


def t_wash(k, s):
    k.reset_scene(s)
    mug = k.resolve("Mug")
    basin = k.resolve("SinkBasin")
    out = {"basin_contents": [x.split("|")[0] for x in k.obj(basin).get("receptacleObjectIds") or []]}
    k.step(action="DirtyObject", objectId=mug, forceAction=True)
    k.pick2(mug)
    ok, err = k.put2(basin)
    if not ok:
        hz = put_with_horizons(k, basin)
        out["into_basin"] = {"ok": False, "err": err[:50], "horizons": hz}
        if not hz["ok"]:
            return out
    out["mug_parents"] = [x.split("|")[0] for x in k.parents(mug)]
    faucet = k.resolve("Faucet")
    out["faucet_on"] = k.interact2("ToggleObjectOn", faucet)[0]
    trace = []
    for i in range(12):
        trace.append(k.obj(mug).get("isDirty"))
        k.step(action="Pass")
    out["isDirty_trace"] = trace
    out["mug_parents_after"] = [x.split("|")[0] for x in k.parents(mug)]
    k.interact2("ToggleObjectOff", faucet)
    # does toggling the faucet off and on again (with the mug already inside) clean it?
    k.interact2("ToggleObjectOn", faucet)
    k.wait(3)
    out["after_retoggle_dirty"] = k.obj(mug).get("isDirty")
    k.interact2("ToggleObjectOff", faucet)
    ok2, err2 = k.step(action="CleanObject", objectId=mug, forceAction=True)
    out["CleanObject_action"] = {"ok": ok2, "err": err2[:60], "dirty": k.obj(mug).get("isDirty")}
    return out


def t_stove(k, s):
    k.reset_scene(s)
    burners = [o for o in k.objects if o["objectType"] == "StoveBurner"]
    info = [{"id": b["objectId"][-12:], "contents": [x.split("|")[0] for x in b.get("receptacleObjectIds") or []],
             "knob": bool(k.knob_for(b["objectId"]))} for b in burners]
    pan = k.resolve("Pan")
    pan_on = [x.split("|")[0] for x in k.parents(pan)]
    k.pick2(pan)
    tried = []
    free = sorted([b for b in burners if not (b.get("receptacleObjectIds") or [])], key=lambda b: k.dist(b["objectId"]))
    for b in free:
        ok, err = k.put2(b["objectId"])
        tried.append({"ok": ok, "err": err[:50]})
        if ok:
            break
    return {"burners": info, "pan_started_on": pan_on, "free_burners": len(free), "tries": tried}


def t_egg(k, s):
    k.reset_scene(s)
    pan = k.resolve("Pan")
    burners = [o for o in k.objects if o["objectType"] == "StoveBurner" and not (o.get("receptacleObjectIds") or [])]
    on_burner = any(k.obj(p)["objectType"] == "StoveBurner" for p in k.parents(pan))
    log = [{"pan_on_burner_at_start": on_burner}]
    if not on_burner:
        k.pick2(pan)
        for b in sorted(burners, key=lambda b: k.dist(b["objectId"])):
            if k.put2(b["objectId"])[0]:
                break
    log.append({"pan_parents": [x.split("|")[0] for x in k.parents(pan)]})
    log += k.run([{"action": "pickup", "object": "Egg"}, {"action": "close", "object": "Fridge"},
                  {"action": "put", "object": "Pan"}, {"action": "crack", "object": "Egg", "in": "Pan"},
                  {"action": "burner_on", "object": "Pan"}])
    trace = []
    for i in range(15):
        ce = next((o for o in k.objects if o["objectType"] == "EggCracked"), None)
        trace.append(None if ce is None else (ce.get("isCooked"), [x.split("|")[0] for x in ce.get("parentReceptacles") or []][:2]))
        k.step(action="Pass")
    burner = next((p for p in k.parents(pan) if k.obj(p)["objectType"] == "StoveBurner"), None)
    return {"log": log, "trace_every_pass": trace[::3],
            "burner_toggled": k.obj(burner).get("isToggled") if burner else None,
            "pan_temp": k.obj(pan).get("temperature")}


TESTS = {"microwave": t_microwave, "salad": t_salad, "wash": t_wash, "stove": t_stove, "egg": t_egg}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6, 7, 9, 10])
    ap.add_argument("--tests", nargs="+", default=list(TESTS))
    ap.add_argument("--out", default="debug.json")
    a = ap.parse_args()
    k = Kitchen(strict=True)
    res = []
    for t in a.tests:
        for s in a.scenes:
            try:
                r = TESTS[t](k, s)
            except Exception as exc:  # noqa: BLE001
                r = {"exception": f"{type(exc).__name__}: {exc}"[:200]}
            res.append({"test": t, "scene": s, **r})
            print(t, s, json.dumps(r, default=str)[:600], flush=True)
    json.dump(res, open(a.out, "w"), indent=1, default=str)
    k.stop()


if __name__ == "__main__":
    main()
