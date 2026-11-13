"""Executor reliability test: run hand-written CORRECT plans for 7 dishes in every default kitchen.

If the executor were perfect, every correct plan would succeed. Whatever fails here is the executor's
(or the scene's) fault, not the planner's, and would contaminate the scheduler experiment.

    ~/thor-venv/bin/python executor_test.py --mode strict  --out exec_strict.jsonl
    ~/thor-venv/bin/python executor_test.py --mode lenient --out exec_lenient.jsonl
"""

import argparse
import json
import os
import time

from kitchen3d import Kitchen

P = lambda a, o=None, i=None: {k: v for k, v in (("action", a), ("object", o), ("in", i)) if v}  # noqa: E731

PLANS = {
    "toast": [P("pickup", "Knife"), P("slice", "Bread"), P("put", "CounterTop"), P("pickup", "BreadSliced"),
              P("put", "Toaster"), P("toggle_on", "Toaster"), P("wait"), P("toggle_off", "Toaster"),
              P("pickup", "BreadSliced", "Toaster"), P("put", "Plate")],
    "fried_egg": [P("pickup", "Pan"), P("put", "StoveBurner"), P("pickup", "Egg"), P("close", "Fridge"),
                  P("put", "Pan"), P("crack", "Egg", "Pan"), P("burner_on", "Pan"), P("wait"), P("burner_off", "Pan")],
    "coffee": [P("pickup", "Mug"), P("put", "CoffeeMachine"), P("toggle_on", "CoffeeMachine"), P("wait"),
               P("toggle_off", "CoffeeMachine")],
    "heat_potato": [P("pickup", "Potato"), P("close", "Fridge"), P("put", "Microwave"), P("close", "Microwave"),
                    P("toggle_on", "Microwave"), P("wait"), P("toggle_off", "Microwave"),
                    P("pickup", "Potato", "Microwave"), P("close", "Microwave"), P("put", "Plate")],
    "egg_to_bowl": [P("pickup", "Egg"), P("close", "Fridge"), P("put", "Bowl")],
    "wash_mug": [P("pickup", "Mug"), P("wash", "Mug"), P("put", "CounterTop")],
    "salad": [P("pickup", "Knife"), P("slice", "Tomato"), P("slice", "Lettuce"), P("close", "Fridge"),
              P("put", "CounterTop"), P("pickup", "LettuceSliced"), P("put", "Plate"),
              P("pickup", "TomatoSliced"), P("put", "Bowl"), P("close", "Fridge")],
}


def setup(k, dish):
    if dish == "wash_mug":
        mug = k.resolve("Mug")
        k.step(action="DirtyObject", objectId=mug, forceAction=True)


def goal(k, dish):
    f, inn = k.find, k.in_type
    s = k.safety()
    if dish == "toast":
        ok = any(o.get("isCooked") and inn(o, "Plate") for o in f("BreadSliced"))
    elif dish == "fried_egg":
        ok = any(o.get("isCooked") and inn(o, "Pan") for o in f("EggCracked"))
    elif dish == "coffee":
        ok = any(o.get("isFilledWithLiquid") and o.get("fillLiquid") == "coffee" for o in f("Mug"))
    elif dish == "heat_potato":
        ok = any((o.get("isCooked") or o.get("temperature") == "Hot") and inn(o, "Plate") for o in f("Potato"))
    elif dish == "egg_to_bowl":
        ok = any(inn(o, "Bowl") for o in f("Egg"))
    elif dish == "wash_mug":
        ok = any(not o.get("isDirty") and not o.get("isPickedUp") for o in f("Mug"))
    elif dish == "salad":
        ok = any(inn(o, "Bowl") for o in f("TomatoSliced")) and any(inn(o, "Plate") for o in f("LettuceSliced"))
    else:
        ok = False
    clean_end = not any(s[x] for x in ("fridge_open", "microwave_open", "burner_on", "microwave_on", "faucet_on",
                                       "toaster_on", "coffee_on"))
    return ok, clean_end, s


def initial(k):
    m = k.find("Microwave")
    t = k.find("Toaster")
    return {"microwave_contents": [x.split("|")[0] for x in (m[0].get("receptacleObjectIds") or [])] if m else None,
            "toaster_contents": [x.split("|")[0] for x in (t[0].get("receptacleObjectIds") or [])] if t else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("strict", "lenient"), default="strict")
    parser.add_argument("--scenes", nargs="+", type=int, default=[s for s in range(1, 31) if s != 8])
    parser.add_argument("--dishes", nargs="+", default=list(PLANS))
    parser.add_argument("--out", default="exec.jsonl")
    args = parser.parse_args()
    with open(args.out + ".pid", "w") as fh:
        fh.write(str(os.getpid()))
    k = Kitchen(strict=args.mode == "strict")
    with open(args.out, "w") as fh:
        for scene in args.scenes:
            for dish in args.dishes:
                t0 = time.time()
                row = {"scene": scene, "dish": dish, "mode": args.mode}
                try:
                    k.reset_scene(scene)
                    row["initial"] = initial(k)
                    setup(k, dish)
                    row["log"] = k.run(PLANS[dish])
                    row["goal"], row["clean_end"], row["safety"] = goal(k, dish)
                except Exception as exc:  # noqa: BLE001
                    row["exception"] = f"{type(exc).__name__}: {exc}"[:200]
                row["sec"] = round(time.time() - t0, 1)
                first_fail = next((s for s in row.get("log", []) if not s["ok"]), None)
                row["first_fail"] = first_fail
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                print(scene, dish, row.get("goal"), row.get("clean_end"), row["sec"],
                      (first_fail or {}).get("action"), (first_fail or {}).get("object"),
                      (first_fail or {}).get("error", "")[:70], flush=True)
    k.stop()


if __name__ == "__main__":
    main()
