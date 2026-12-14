"""Planner and verifier backed by gpt-6-luna (OpenAI Responses API).

Reasoning levels follow the scheduler: 0 = no call, 1 = planner, 2 = planner then verifier.
Each call has a client-side timeout and an output cap; timeouts, truncation, HTTP errors and
unparsable answers all fall back to the executor's own choice, and their cost is still counted.
The API key is read from OPENAI_API_KEY and is never printed or logged.
"""

import json
import os
import re
import time
import urllib.error
import urllib.request

MODEL = "gpt-6-luna"
URL = "https://api.openai.com/v1/responses"


def _format(candidates):
    return "\n".join(f"[{i}] {c['type']} (on: {c['on']}; {c['distance']} m away)"
                     for i, c in enumerate(candidates))


def planner_prompt(instruction, candidates, kind):
    goal = "the object the robot should pick up" if kind == "pick" else \
           "the receptacle where the robot should put the object it is holding"
    return (f"You are the planner of a household robot.\nInstruction: \"{instruction}\"\n"
            f"Choose {goal}. Candidates:\n{_format(candidates)}\n"
            'Reply with JSON only: {"choice": <index>, "reason": "<at most 12 words>"}')


def verifier_prompt(instruction, candidates, kind, proposal):
    goal = "object to pick up" if kind == "pick" else "receptacle to put the held object in or on"
    return (f"You verify a household robot's plan.\nInstruction: \"{instruction}\"\n"
            f"Candidates for the {goal}:\n{_format(candidates)}\n"
            f"The planner proposed [{proposal}]. If it is correct, keep it; otherwise give the correct index.\n"
            'Reply with JSON only: {"accept": true|false, "choice": <index>}')


def call(prompt, effort, timeout=20.0, max_output_tokens=1000):
    body = {"model": MODEL, "input": prompt, "max_output_tokens": max_output_tokens,
            "reasoning": {"effort": effort}}
    request = urllib.request.Request(URL, data=json.dumps(body).encode(), method="POST", headers={
        "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}", "Content-Type": "application/json"})
    start = time.time()
    record = {"effort": effort, "status": "ok", "input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read())
    except urllib.error.HTTPError as error:
        record.update(status=f"http_{error.code}", seconds=time.time() - start)
        return record, None
    except Exception as error:  # timeout or network error
        record.update(status="timeout" if "timed out" in str(error).lower() else "network_error",
                      seconds=time.time() - start)
        return record, None
    usage = data.get("usage") or {}
    record.update(seconds=time.time() - start, input_tokens=usage.get("input_tokens", 0),
                  output_tokens=usage.get("output_tokens", 0),
                  reasoning_tokens=(usage.get("output_tokens_details") or {}).get("reasoning_tokens", 0))
    if data.get("status") != "completed":
        record["status"] = "truncated"
        return record, None
    text = "".join(c.get("text", "") for o in data.get("output", []) if o.get("type") == "message"
                   for c in o.get("content", []))
    match = re.search(r"\{.*\}", text, re.S)
    try:
        return record, json.loads(match.group(0)) if match else None
    except json.JSONDecodeError:
        record["status"] = "parse_error"
        return record, None


def reason(level, instruction, candidates, kind, fallback, plan_effort="low", verify_effort="low"):
    """Return (choice, call_records). Invalid or missing answers keep the fallback choice."""
    records, choice = [], fallback
    if level == 0:
        return choice, records
    record, answer = call(planner_prompt(instruction, candidates, kind), plan_effort)
    records.append({"role": "planner", **record})
    if answer is not None and isinstance(answer.get("choice"), int) and 0 <= answer["choice"] < len(candidates):
        choice = answer["choice"]
    elif record["status"] == "ok":
        record["status"] = records[-1]["status"] = "parse_error"
    if level == 2:
        record, answer = call(verifier_prompt(instruction, candidates, kind, choice), verify_effort)
        records.append({"role": "verifier", **record})
        if answer is not None and isinstance(answer.get("choice"), int) and 0 <= answer["choice"] < len(candidates):
            choice = answer["choice"]
        elif record["status"] == "ok":
            records[-1]["status"] = "parse_error"
    return choice, records


# ===== C1b: instance-level grounding and multi-step planning =====

def _format_detailed(candidates):
    return "\n".join(f"[{i}] {c['type']} (in/on: {c['on']}; x={c['x']}, z={c['z']}, height={c['height']} m; "
                     f"nearest landmark: {c['near']}; {c['distance']} m from robot)"
                     for i, c in enumerate(candidates))


def instance_prompt(instruction, candidates, kind):
    goal = "the specific object the robot should pick up" if kind == "pick" else \
           "the specific receptacle where the robot should put the object it is holding"
    return (f"You are the planner of a household robot.\nInstruction: \"{instruction}\"\n"
            f"Choose {goal}. Several candidates may share a type; use the instruction's spatial cues "
            f"(e.g. 'by the coffee machine', 'second drawer', 'on the counter') to pick the exact one.\n"
            f"Candidates:\n{_format_detailed(candidates)}\n"
            'Reply with JSON only: {"choice": <index>, "reason": "<at most 15 words>"}')


ACTIONS = ("pickup", "put", "open", "close", "toggle_on", "toggle_off")


def plan_prompt(instruction, pickupable, receptacles, toggleable):
    return (f"You are the planner of a household robot in a simulated home.\nInstruction: \"{instruction}\"\n"
            f"Object types present that can be picked up: {', '.join(sorted(pickupable))}.\n"
            f"Receptacle types present: {', '.join(sorted(receptacles))}.\n"
            f"Types that can be switched on/off: {', '.join(sorted(toggleable))}.\n"
            "Write the full step list that accomplishes the instruction. Allowed actions: "
            "pickup <type>, put <receptacle type> (puts the held object there), open <type>, close <type>, "
            "toggle_on <type>, toggle_off <type>. The robot walks to each object automatically and holds "
            "one object at a time. Closed containers (fridge, microwave, cabinet, drawer) must be opened "
            "before putting something in or taking it out. Heating is done in a Microwave that is switched "
            "on with the object inside; cooling by putting the object in the Fridge; cleaning by putting "
            "the object in a SinkBasin and switching the Faucet on; examining in light by holding the "
            "object while a lamp is on.\n"
            'Reply with JSON only: {"steps": [{"action": "<action>", "object": "<type>"}, ...]}')


def ask(prompt, effort, max_output_tokens=2000, timeout=60.0):
    """One planner call; returns (record, parsed JSON or None)."""
    return call(prompt, effort, timeout=timeout, max_output_tokens=max_output_tokens)


def spatial_prompt(instruction, candidates, landmarks, kind):
    goal = "the specific object to pick up" if kind == "pick" else "the specific receptacle to use"
    marks = "\n".join(f"- {m['type']}: x={m['x']}, z={m['z']}, height={m['height']} m" for m in landmarks)
    return (f"You are the planner of a household robot.\nInstruction: \"{instruction}\"\n"
            f"Choose {goal}. Positions are in metres on the floor plane (x, z) plus height above the floor.\n"
            f"Landmarks:\n{marks}\nCandidates:\n{_format_detailed(candidates)}\n"
            'Reply with JSON only: {"choice": <index>, "reason": "<at most 15 words>"}')
