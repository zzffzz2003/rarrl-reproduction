"""AI2-THOR delivery evaluation with a fixed executor and capped requests."""

from dataclasses import dataclass
import hashlib
import json
import math
import time

import numpy as np

from .io import write_csv, write_json
from .learning import ActorCritic
from .sequence import features

CAPS = ((), (256,), (512, 512))
RESET_ACTIONS = {"TeleportFull", "SetObjectPoses", "SetObjectToggles"}
MOTION = ("MoveAhead", "RotateLeft", "RotateRight", "LookDown", "LookUp")
PROMPTS = {
    "planner": 'Select the next allowed action. Return JSON {"choice": "<candidate id>"}.',
    "verifier": 'Review the proposal. Return JSON {"choice": "<allowed candidate id>"}.',
}


@dataclass
class Budget:
    requests: int
    tokens: int
    used_requests: int = 0
    used_tokens: int = 0

    def __post_init__(self):
        if min(self.requests, self.tokens) <= 0:
            raise ValueError("Request and token budgets must be positive")

    @property
    def fraction(self):
        return min(1 - self.used_requests / self.requests, 1 - self.used_tokens / self.tokens)

    def mask(self):
        return tuple(self.used_requests + len(caps) <= self.requests
                     and self.used_tokens + sum(caps) <= self.tokens for caps in CAPS)

    def charge(self, cap, used):
        if self.used_requests == self.requests or self.used_tokens + cap > self.tokens:
            raise ValueError("Request was not reserved within the episode budget")
        self.used_requests += 1
        self.used_tokens += cap if used is None or not 0 <= used <= cap else used


class MockReasoner:
    model = "mock"

    def request(self, role, prompt, context, cap):
        chosen = context["proposed"] if role == "verifier" else context["candidates"][0]["id"]
        return json.dumps({"choice": chosen}), 0, min(cap, 8), self.model


class OpenAIReasoner:
    def __init__(self, model, timeout):
        from openai import OpenAI, OpenAIError

        self.model = model
        self.error = OpenAIError
        self.client = OpenAI(max_retries=0, timeout=timeout)

    def request(self, role, prompt, context, cap):
        response = self.client.chat.completions.create(
            model=self.model, temperature=.2, top_p=1,
            max_completion_tokens=cap, response_format={"type": "json_object"},
            messages=[{"role": "system", "content": prompt},
                      {"role": "user", "content": json.dumps(context, ensure_ascii=False)}],
        )
        usage = response.usage
        content = response.choices[0].message.content if response.choices else None
        return content, (usage.prompt_tokens if usage else None), (
            usage.completion_tokens if usage else None
        ), response.model


def decide(level, budget, reasoner, context, log):
    if level not in range(len(CAPS)) or not budget.mask()[level]:
        raise ValueError("Policy chose an unaffordable reasoning level")
    ids = {item["id"] for item in context["candidates"]}
    fallback = context["candidates"][0]["id"]
    chosen = fallback
    failed = False
    for role, cap in zip(("planner", "verifier"), CAPS[level]):
        prompt = PROMPTS[role]
        start = time.perf_counter()
        content = input_tokens = output_tokens = None
        model = reasoner.model
        status = "ok"
        try:
            content, input_tokens, output_tokens, model = reasoner.request(
                role, prompt, {**context, "proposed": chosen}, cap
            )
        except getattr(reasoner, "error", OSError) as exc:
            status = type(exc).__name__
        seconds = time.perf_counter() - start
        budget.charge(cap, output_tokens)
        if status == "ok":
            try:
                parsed = json.loads(content)
                candidate = parsed.get("choice") if isinstance(parsed, dict) else None
                if not isinstance(candidate, str) or candidate not in ids:
                    raise ValueError("Choice outside the whitelist")
                chosen = candidate
            except (ValueError, TypeError):
                status = "invalid_output"
        log({"level": level, "role": role, "model": model, "seconds": seconds,
             "prompt_hash": hashlib.sha256(prompt.encode()).hexdigest(), "output_cap": cap,
             "input_tokens": input_tokens, "output_tokens": output_tokens, "status": status})
        if status != "ok":
            failed = True
            chosen = fallback
            break
    return chosen, failed


class ThorExecutor:
    def __init__(self, controller):
        self.controller = controller

    @property
    def metadata(self):
        return self.event.metadata

    def reset(self, task):
        self.event = self.controller.reset(scene=task["scene"])
        for action in task.get("init", ()):
            if action.get("action") not in RESET_ACTIONS:
                raise ValueError(f"Unsupported initialization action: {action.get('action')}")
            self.event = self.controller.step(**action)
            if not self.metadata["lastActionSuccess"]:
                raise RuntimeError(f"Scene initialization failed for {task['id']}: "
                                   f"{self.metadata.get('errorMessage', '')}")
        self.object_id = self.resolve(task, "object", "pickupable")
        self.receptacle_id = self.resolve(task, "receptacle", "receptacle")
        self.history = []
        self.last_action = None
        if self.success:
            raise ValueError(f"{task['id']} starts with its goal already satisfied")

    def resolve(self, task, key, capability):
        objects = self.metadata["objects"]
        if f"{key}_id" in task:
            matches = [o["objectId"] for o in objects if o["objectId"] == task[f"{key}_id"]]
        else:
            wanted = task[f"{key}_type"].casefold()
            matches = [o["objectId"] for o in objects if o.get(capability)
                       and o["objectType"].casefold() == wanted]
        if not matches:
            raise ValueError(f"{task['id']}: could not resolve {key}")
        return min(matches)

    def object(self, object_id):
        return next(o for o in self.metadata["objects"] if o["objectId"] == object_id)

    @property
    def success(self):
        parents = self.object(self.object_id).get("parentReceptacles") or []
        return self.receptacle_id in parents

    @property
    def holding(self):
        return any(o["objectId"] == self.object_id for o in self.metadata["inventoryObjects"])

    def stage(self):
        if self.holding:
            return 3
        return 2 if self.object(self.object_id).get("visible") else 0

    def candidates(self):
        holding = self.holding
        target = self.object(self.receptacle_id if holding else self.object_id)
        items = []
        if target.get("visible"):
            if holding and target.get("openable") and not target.get("isOpen"):
                items.append({"action": "OpenObject", "objectId": self.receptacle_id})
            elif holding:
                items.append({"action": "PutObject", "objectId": self.receptacle_id})
            else:
                items.append({"action": "PickupObject", "objectId": self.object_id})
        agent = self.metadata["agent"]
        dx = target["position"]["x"] - agent["position"]["x"]
        dz = target["position"]["z"] - agent["position"]["z"]
        delta = (math.degrees(math.atan2(dx, dz)) - agent["rotation"]["y"] + 180) % 360 - 180
        direction = "RotateRight" if delta > 0 else "RotateLeft"
        preferred = direction if abs(delta) > 45 else "MoveAhead"
        items.extend({"action": name} for name in dict.fromkeys((preferred, *MOTION)))
        if self.history and not self.history[-1][1]:
            items.sort(key=lambda action: action == self.last_action)
        return items

    def step(self, action):
        stage = self.stage()
        self.event = self.controller.step(**action)
        ok = bool(self.metadata["lastActionSuccess"])
        self.history.append((stage, ok))
        self.last_action = action
        return ok


class FixtureController:
    """Tiny mock only for verifying control flow and output schema."""

    def reset(self, scene):
        self.held = self.placed = False
        return self.event()

    def event(self):
        return type("Event", (), {"metadata": {
            "objects": [
                {"objectId": "fixture-object", "objectType": "Apple", "pickupable": True,
                 "visible": True, "position": {"x": 0, "z": 1},
                 "parentReceptacles": ["fixture-target"] if self.placed else []},
                {"objectId": "fixture-target", "objectType": "Bowl", "receptacle": True,
                 "visible": True, "position": {"x": 0, "z": 1}},
            ],
            "inventoryObjects": [{"objectId": "fixture-object"}] if self.held else [],
            "agent": {"position": {"x": 0, "z": 0}, "rotation": {"y": 0}},
            "lastActionSuccess": True,
        }})()

    def step(self, action, **kwargs):
        if action == "PickupObject":
            self.held = True
        if action == "PutObject" and self.held:
            self.held, self.placed = False, True
        return self.event()

    def stop(self):
        pass


def prepare_alfred(data_root, split_path, output, calibration, test, seed):
    """Select simple pick-and-place tasks from local ALFRED trajectories."""
    import random

    splits = json.loads(split_path.read_text(encoding="utf-8"))
    candidates = {}
    for partition in ("valid_seen", "valid_unseen"):
        for entry in splits[partition]:
            identifier = entry["task"]
            if identifier in candidates or identifier.split("/")[0].split("-")[0] != (
                "pick_and_place_simple"
            ):
                continue
            path = data_root / partition / identifier / "traj_data.json"
            if not path.is_file():
                path = data_root / identifier / "traj_data.json"
            if not path.is_file():
                continue
            traj = json.loads(path.read_text(encoding="utf-8"))
            scene, goal = traj["scene"], traj["pddl_params"]
            source_pose = scene["init_action"]
            position = source_pose.get("position") or {k: source_pose[k] for k in ("x", "y", "z")}
            rotation = source_pose["rotation"]
            if not isinstance(rotation, dict):
                rotation = {"x": 0, "y": rotation, "z": 0}
            init = []
            if scene.get("object_toggles"):
                init.append({"action": "SetObjectToggles", "objectToggles": scene["object_toggles"]})
            if scene.get("object_poses"):
                init.append({"action": "SetObjectPoses", "objectPoses": scene["object_poses"]})
            init.append({"action": "TeleportFull", "position": position, "rotation": rotation,
                         "horizon": source_pose.get("horizon", 0), "standing": True})
            candidates[identifier] = {
                "id": identifier, "scene": f"FloorPlan{scene['scene_num']}", "partition": partition,
                "instruction": traj["turk_annotations"]["anns"][0]["task_desc"],
                "object_type": goal["object_target"], "receptacle_type": goal["parent_target"],
                "init": init,
            }
    # Take at most one task per scene to keep the two subsets disjoint.
    order = sorted(candidates)
    random.Random(seed).shuffle(order)
    selected = {}
    for identifier in order:
        row = candidates[identifier]
        selected.setdefault(row["scene"], row)
    count = calibration + test
    if len(selected) < count:
        raise ValueError(f"Only {len(selected)} available simple pick/place scenes; need {count}")
    with (output / "thor_manifest.jsonl").open("w", encoding="utf-8") as manifest:
        for index, row in enumerate(list(selected.values())[:count]):
            split = "calibration" if index < calibration else "test"
            manifest.write(json.dumps({**row, "split": split}, ensure_ascii=False) + "\n")


def evaluate_thor(config, args, output):
    cfg = config["thor"]
    if not 0 < cfg["max_steps"] <= 50 or not 0 <= cfg["threshold"] <= 1:
        raise ValueError("Use a positive horizon up to 50 and threshold in [0, 1]")
    tasks = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines()
             if line.strip()]
    split_scenes = {name: {t["scene"] for t in tasks if t["split"] == name}
                    for name in ("calibration", "test")}
    if split_scenes["calibration"] & split_scenes["test"]:
        raise ValueError("Calibration and test scenes overlap")
    tasks = [task for task in tasks if task["split"] == args.split]
    if not tasks or len({task["id"] for task in tasks}) != len(tasks):
        raise ValueError("Selected split must contain tasks with unique IDs")
    if args.backend == "api" and args.dry_run:
        raise ValueError("Fixture mode uses mock requests")
    policies = ["planner_only", "planner_verifier"] if args.split == "calibration" else [
        "act", "threshold"
    ]
    model = ActorCritic.load(args.weights) if args.weights else None
    if model and args.split == "test":
        if model.params[0].shape[0] != len(features(0, 0, 0, 1, [])) or model.params[-1].size != 4:
            raise ValueError("Load a three-level stage B checkpoint for transfer")
        policies.append("ppo")
    reasoner = (OpenAIReasoner(cfg["model"], cfg["timeout"]) if args.backend == "api"
                else MockReasoner())
    if args.dry_run:
        controller = FixtureController()
    else:
        from ai2thor.controller import Controller
        if cfg["headless"]:
            from ai2thor.platform import CloudRendering
            controller = Controller(platform=CloudRendering, rotateStepDegrees=90)
        else:
            controller = Controller(rotateStepDegrees=90)
    executor = ThorExecutor(controller)
    backend = "fixture" if args.dry_run else args.backend
    write_json(output / "run.json", {"backend": backend, "config": config,
                                    "manifest": str(args.manifest), "split": args.split,
                                    "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                                    "weights": str(args.weights) if args.weights else None,
                                    "weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest()
                                    if args.weights else None,
                                    "task_ids": [task["id"] for task in tasks]})
    episodes = []
    try:
        with (output / "api_calls.jsonl").open("w", encoding="utf-8") as calls, (
            output / "steps.jsonl"
        ).open("w", encoding="utf-8") as trace:
            for index, task in enumerate(tasks):
                offset = index % len(policies)
                for name in policies[offset:] + policies[:offset]:
                    row = thor_episode(executor, reasoner, model, task, name, cfg, calls, trace)
                    episodes.append({**row, "backend": backend})
                    write_csv(output / "episodes.csv", episodes)
    finally:
        controller.stop()
    summary = []
    for name in policies:
        group = [row for row in episodes if row["policy"] == name]
        row = {"policy": name, "episodes": len(group), "backend": backend}
        for field in ("success", "steps", "requests", "charged_output_tokens", "input_tokens",
                      "known_output_tokens", "unknown_usage_calls", "api_seconds", "env_seconds",
                      "total_seconds", "fallbacks"):
            row[field] = sum(r[field] for r in group) / len(group)
        summary.append(row)
    write_csv(output / "summary.csv", summary)
    if args.split == "calibration":
        events = [json.loads(line) for line in
                  (output / "api_calls.jsonl").read_text(encoding="utf-8").splitlines()]
        calibration = []
        for level, role in ((1, "planner"), (2, "planner"), (2, "verifier")):
            selected = [r for r in events if r["level"] == level and r["role"] == role]
            if not selected:
                continue
            row = {"backend": backend, "level": level, "role": role, "requests": len(selected),
                   "errors": sum(r["status"] != "ok" for r in selected)}
            for field in ("seconds", "input_tokens", "output_tokens"):
                values = [r[field] for r in selected if r[field] is not None]
                if values:
                    row.update({f"{field}_mean": float(np.mean(values)),
                                f"{field}_median": float(np.median(values)),
                                f"{field}_p95": float(np.percentile(values, 95))})
            calibration.append(row)
        write_csv(output / "calibration.csv", calibration)
    else:
        from .report import interval
        cells = {(r["task"], r["policy"]): r for r in episodes}
        contrasts = []
        for name in policies[1:]:
            for field in ("success", "requests", "charged_output_tokens", "total_seconds",
                          "api_seconds", "env_seconds"):
                values = [cells[task["id"], name][field] - cells[task["id"], "act"][field]
                          for task in tasks]
                contrasts.append({"backend": backend, "policy": name, "reference": "act",
                                  "metric": field, **interval(values)})
        write_csv(output / "paired.csv", contrasts)


def thor_episode(executor, reasoner, model, task, name, cfg, calls, trace):
    executor.reset(task)
    budget = Budget(cfg["requests"], cfg["output_tokens"])
    api_seconds = env_seconds = fallbacks = steps = 0
    input_tokens = output_tokens = unknown = 0
    start = time.perf_counter()
    for t in range(cfg["max_steps"]):
        mask = budget.mask()
        history = executor.history[-4:]
        uncertainty = sum(not ok for _, ok in history) / len(history) if history else 0
        stage = executor.stage()
        obs = features(stage, .75 if executor.holding else .5 if stage == 2 else 0,
                       min(t / 50, 1), budget.fraction, history)
        level = 0
        if name == "ppo":
            level = model.choose(obs, mask)
        elif name == "threshold" and uncertainty >= cfg["threshold"]:
            level = max(i for i, legal in enumerate(mask) if legal)
        elif name == "planner_only" and mask[1]:
            level = 1
        elif name == "planner_verifier" and mask[2]:
            level = 2
        candidates = executor.candidates()
        context = {"instruction": task["instruction"], "stage": stage, "recent": history,
                   "candidates": [{"id": str(i), **action} for i, action in enumerate(candidates)]}

        def log(event):
            nonlocal api_seconds, input_tokens, output_tokens, unknown
            api_seconds += event["seconds"]
            input_tokens += event["input_tokens"] or 0
            output_tokens += event["output_tokens"] or 0
            unknown += event["input_tokens"] is None or event["output_tokens"] is None
            calls.write(json.dumps({"task": task["id"], "policy": name, "step": t, **event}) + "\n")
            calls.flush()

        action_id, fallback = decide(level, budget, reasoner, context, log)
        action = candidates[int(action_id)]
        fallbacks += fallback
        before = time.perf_counter()
        ok = executor.step(action)
        env_seconds += time.perf_counter() - before
        steps = t + 1
        trace.write(json.dumps({"task": task["id"], "policy": name, "step": t, "level": level,
                                "action": action, "action_ok": ok, "goal": executor.success,
                                "requests_left": budget.requests - budget.used_requests,
                                "output_tokens_left": budget.tokens - budget.used_tokens}) + "\n")
        if executor.success:
            break
    trace.flush()
    return {"task": task["id"], "policy": name, "success": int(executor.success), "steps": steps,
            "requests": budget.used_requests, "charged_output_tokens": budget.used_tokens,
            "input_tokens": input_tokens, "known_output_tokens": output_tokens,
            "unknown_usage_calls": unknown, "api_seconds": api_seconds, "env_seconds": env_seconds,
            "total_seconds": time.perf_counter() - start, "fallbacks": fallbacks}
