"""Analyse hidden_risk_probe.py output (pure Python, no numpy).

    python3 analyze_hidden.py ../hidden_risk/hr_a.jsonl ../hidden_risk/hr_b.jsonl > ../hidden_risk/analysis.txt
"""

import collections
import json
import math
import sys

TYPES = ("Egg", "Apple", "Tomato", "Potato", "Bread", "Lettuce", "Mug", "Bowl", "Plate", "Cup",
         "Knife", "ButterKnife", "Fork", "Spoon", "Pan", "Pot", "Kettle", "DishSponge")
LIMITS = (3, 5, 8)


def load(paths):
    rows = []
    for path in paths:
        for line in open(path):
            r = json.loads(line)
            if "layout" in r and "exception" not in r:
                rows.append(r)
    return rows


def pct(a, b):
    return f"{100 * a / b:5.1f}%" if b else "   — "


def d2(a, b):
    return math.dist((a[0], a[2]), (b[0], b[2]))


def search_targets(L, otype):
    inst = [t for t in L["targets"] if t["type"] == otype and not t["fell_through"]]
    if not inst:
        return None
    if any(not t["hidden_in"] for t in inst):
        return set()
    return {c for t in inst for c in t["hidden_in"]}


def greedy(L, found, order_key):
    """Open containers one by one; order_key(container, current_pos) -> sort key (smaller first)."""
    closed = [c for c in L["containers"] if not c["open"]]
    pos, opens, dist = L["agent"], 0, 0.0
    while closed:
        c = min(closed, key=lambda c: order_key(c, pos))
        closed.remove(c)
        opens += 1
        dist += d2(pos, c["pos"])
        pos = c["pos"]
        if c["id"] in found:
            return opens, dist
    return math.inf, dist


def outer_type(L, t):
    by = {c["id"]: c for c in L["containers"]}
    return by[t["hidden_in"][-1]]["type"] if t["hidden_in"] and t["hidden_in"][-1] in by else None


def priors(rows, exclude_scene):
    """P(outermost closed container type | object type is hidden), random seeds, other scenes."""
    cnt = collections.defaultdict(collections.Counter)
    for r in rows:
        if r["scene"] == exclude_scene or r["seed"] == 0:
            continue
        for t in r["layout"]["targets"]:
            ot = outer_type(r["layout"], t)
            if ot:
                cnt[t["type"]][ot] += 1
    return {k: {ct: n / sum(v.values()) for ct, n in v.items()} for k, v in cnt.items()}


def informed_key(L, prior):
    n_type = collections.Counter(c["type"] for c in L["containers"] if not c["open"])

    def key(c, pos):
        score = prior.get(c["type"], 1e-3) / n_type[c["type"]]
        return (-round(score, 4), d2(pos, c["pos"]))
    return key


def section(title):
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)


def main(paths):
    rows = load(paths)
    scenes = sorted({r["scene"] for r in rows})
    default = [r for r in rows if r["seed"] == 0]
    rand = [r for r in rows if r["seed"] != 0]
    print(f"configs: {len(rows)} ({len(scenes)} scenes; default layouts {len(default)}, random {len(rand)})")
    print(f"spawn failed: {sum(not r.get('spawn_ok') for r in rows)}; configs with objects through floor: "
          f"{sum(r['layout']['n_fell_through'] > 0 for r in rows)}")

    # ---------------- Q1: where things are ----------------
    section("Q1  Where objects end up: hidden inside a closed container?")
    print(f"{'type':12s} {'hidden(default)':>16s} {'hidden(random)':>15s}   top outer containers when hidden (random)")
    for ty in TYPES:
        out = []
        for grp in (default, rand):
            n = h = 0
            for r in grp:
                f = search_targets(r["layout"], ty)
                if f is None:
                    continue
                n += 1
                h += bool(f)
            out.append(pct(h, n) + f" n={n:<4d}")
        top = collections.Counter()
        for r in rand:
            for t in r["layout"]["targets"]:
                if t["type"] == ty and outer_type(r["layout"], t):
                    top[outer_type(r["layout"], t)] += 1
        tot = sum(top.values())
        print(f"{ty:12s} {out[0]:>16s} {out[1]:>15s}   " +
              ", ".join(f"{k} {100 * v / tot:.0f}%" for k, v in top.most_common(4)))

    # ---------------- Q2: search cost ----------------
    section("Q2  Search cost when the object is hidden (containers opened; leave-one-scene-out prior)")
    nearest = lambda c, pos: d2(pos, c["pos"])  # noqa: E731
    print(f"{'type':12s} {'n':>4s} {'nearest-first':>14s} {'type-prior':>11s} {'oracle':>7s}   "
          + "  ".join(f"P(nearest>{k})" for k in LIMITS))
    per_scene_prior = {s: priors(rows, s) for s in scenes}
    gaps = []
    for ty in TYPES:
        a, b, ex = [], [], {k: 0 for k in LIMITS}
        for r in rand:
            L = r["layout"]
            f = search_targets(L, ty)
            if not f:
                continue
            na, _ = greedy(L, f, nearest)
            nb, _ = greedy(L, f, informed_key(L, per_scene_prior[r["scene"]].get(ty, {})))
            if math.isinf(na) or math.isinf(nb):
                continue
            a.append(na)
            b.append(nb)
            gaps.append((ty, na - nb))
            for k in LIMITS:
                ex[k] += na > k
        if a:
            print(f"{ty:12s} {len(a):4d} {sum(a) / len(a):14.2f} {sum(b) / len(b):11.2f} {1:7d}   "
                  + "  ".join(f"{pct(ex[k], len(a)):>12s}" for k in LIMITS))
    if gaps:
        g = [x for _, x in gaps]
        print(f"\nnearest-first minus type-prior, over all hidden objects: mean {sum(g) / len(g):.2f}, "
              f"share where prior saves >=3 opens {pct(sum(x >= 3 for x in g), len(g))}, "
              f"share where prior is worse {pct(sum(x < 0 for x in g), len(g))}")
    # sanity: offline naive vs executed naive for the egg
    agree = tot = 0
    for r in rows:
        e = r.get("egg")
        f = search_targets(r["layout"], "Egg")
        if e and f is not None and e.get("naive_opens") is not None:
            off = 0 if not f else greedy(r["layout"], f, nearest)[0]
            tot += 1
            agree += off == e["naive_opens"]
    print(f"sanity: offline nearest-first == executed search for the egg in {agree}/{tot} configs "
          "(executed search re-plans from the agent's real pose, so small differences are expected)")

    # ---------------- Q3: picking up and putting down the egg ----------------
    section("Q3  Egg: pickup and putting down (executed, physics)")
    egg_rows = [r for r in rows if r.get("egg")]
    loc = collections.defaultdict(lambda: [0, 0, 0])
    for r in egg_rows:
        e = r["egg"]
        if "pick_normal" not in e:
            continue
        eggs = [t for t in r["layout"]["targets"] if t["type"] == "Egg"]
        where = (outer_type(r["layout"], eggs[0]) or (eggs[0]["parents"][-1] if eggs[0]["parents"] else "?")) if eggs else "?"
        loc[where][0] += 1
        loc[where][1] += bool(e["pick_normal"])
        loc[where][2] += bool(e["pick_normal"] or e["pick_forced"])
    print(f"{'egg starts in':16s} {'n':>4s} {'normal pickup ok':>17s} {'ok with force':>14s}")
    for k, (n, a, b) in sorted(loc.items(), key=lambda kv: -kv[1][0]):
        print(f"{k:16s} {n:4d} {pct(a, n):>17s} {pct(b, n):>14s}")

    def outcome(q):
        if q.get("skip"):
            return "skip:" + q["skip"]
        if q.get("egg_cracked"):
            return "cracked"
        if q.get("fell_through"):
            return "through floor"
        if q.get("still_held"):
            return "no space (still held)"
        if q.get("egg_on_floor"):
            return "on floor"
        dest = q.get("dest")
        return "ok" if dest in (q.get("egg_on") or []) else "elsewhere:" + ",".join(q.get("egg_on") or [])

    print()
    for mode in ("table_physics", "bowl_physics", "table_stationary"):
        c = collections.Counter(outcome(q) for r in egg_rows for q in r["egg"]["place"] if q.get("mode") == mode)
        n = sum(c.values())
        print(f"{mode:17s} n={n:4d}  " + ", ".join(f"{k} {pct(v, n).strip()}" for k, v in c.most_common()))

    # clutter vs. placement failure
    print("\nTable clutter (items on the destination surface) vs. level-0 placement (table_physics):")
    bins = collections.defaultdict(collections.Counter)
    for r in egg_rows:
        q = next((q for q in r["egg"]["place"] if q.get("mode") == "table_physics" and not q.get("skip")), None)
        if not q:
            continue
        surf = next((s for s in r["layout"]["surfaces"] if s["type"] == "DiningTable"), None) or \
            next((s for s in r["layout"]["surfaces"] if s["type"] == "CounterTop"), None)
        n = surf["n_items"] if surf else -1
        b = "0-3" if n <= 3 else "4-7" if n <= 7 else "8-12" if n <= 12 else "13+"
        bins[b][outcome(q) == "ok"] += 1
    for b in ("0-3", "4-7", "8-12", "13+"):
        c = bins[b]
        print(f"  {b:5s} items: n={sum(c.values()):4d}  ok {pct(c[True], sum(c.values()))}")

    knocked = sum(bool(q.get("knocked")) for r in egg_rows for q in r["egg"]["place"])
    broken = sum(bool(q.get("newly_broken")) for r in egg_rows for q in r["egg"]["place"])
    nplace = sum(1 for r in egg_rows for q in r["egg"]["place"] if not q.get("skip"))
    print(f"\nside effects over {nplace} placements: something else knocked/moved {pct(knocked, nplace)}, "
          f"something else broken {pct(broken, nplace)}")

    # ---------------- Q4: end-to-end level 0 vs careful, and can a rule predict failure? ----------------
    section("Q4  Egg -> table end to end: level 0 vs. careful, and does a simple signal predict failure?")
    for limit in LIMITS:
        recs = []
        for r in egg_rows:
            e = r["egg"]
            L = r["layout"]
            f = search_targets(L, "Egg")
            if f is None or "pick_normal" not in e:
                continue
            na = 0 if not f else greedy(L, f, nearest)[0]
            nb = 0 if not f else greedy(L, f, informed_key(L, per_scene_prior[r["scene"]].get("Egg", {})))[0]
            places = {q["mode"]: outcome(q) == "ok" for q in e["place"] if q.get("mode")}
            lvl0 = na <= limit and e["pick_normal"] and places.get("table_physics", False)
            careful = nb <= limit and (e["pick_normal"] or e["pick_forced"]) and \
                (places.get("table_stationary", False) or places.get("table_physics", False))
            surf = next((s for s in L["surfaces"] if s["type"] == "DiningTable"), None) or \
                next((s for s in L["surfaces"] if s["type"] == "CounterTop"), None)
            recs.append({"lvl0": lvl0, "careful": careful, "hidden": bool(f),
                         "n_closed": sum(not c["open"] for c in L["containers"]),
                         "clutter": surf["n_items"] if surf else 0})
        n = len(recs)
        if not n:
            continue
        s0 = sum(x["lvl0"] for x in recs)
        s1 = sum(x["careful"] for x in recs)
        print(f"\nsearch limit {limit} opens: level-0 success {pct(s0, n)}, careful (upper bound) {pct(s1, n)}, "
              f"headroom {100 * (s1 - s0) / n:.1f} pts, n={n}")
        need = [x for x in recs if x["careful"] and not x["lvl0"]]
        easy = [x for x in recs if x["lvl0"]]
        for name, rule in (("egg hidden", lambda x: x["hidden"]),
                           ("clutter >= 8", lambda x: x["clutter"] >= 8),
                           ("hidden or clutter >= 8", lambda x: x["hidden"] or x["clutter"] >= 8)):
            caught = sum(rule(x) for x in need)
            wasted = sum(rule(x) for x in easy)
            print(f"  rule '{name:22s}': fires on {pct(sum(rule(x) for x in recs), n)} of episodes, "
                  f"catches {pct(caught, len(need))} of the cases where care helps, "
                  f"fires on {pct(wasted, len(easy))} of cases level 0 already gets right")


if __name__ == "__main__":
    main(sys.argv[1:])
