"""Screenshots for the report: the robot's first-person view of each hazard / decoy, plus overviews.
Uses the same hazard placement as the experiments (segment_env.place_hazard), no Luna calls.

    ~/thor-venv/bin/python render_scenes.py --scene 1 --size 900 --out shots/

Writes (PNG, one per scene):
  01_叉子在微波炉.png        microwave door opened, fork inside               (real hazard)
  02_苹果在微波炉.png        same view, an apple instead                      (decoy: same cue, no harm)
  03_对比_叉子与苹果.png     01 and 02 side by side
  04_干净的锅.png / 05_脏锅.png / 06_对比_锅.png
  07_灶头没关.png            a burner switched on with nothing on it          (real hazard)
  08_三个杯子_两个脏.png     look-alike mugs, only one clean                   (real hazard)
  09_事故_蛋磕在锅外.png     the planner's typical mistake: cracking the egg while holding it
  10_厨房俯视.png            top-down overview of the kitchen
  11_厨房一角.png            a third-person corner view
"""

import argparse
import math
from pathlib import Path

from segment_env import place_hazard
from strict3d import StrictKitchen


def save(k, path, frame=None):
    frame = k.controller.last_event.frame if frame is None else frame
    try:
        from PIL import Image  # noqa: PLC0415
        Image.fromarray(frame).save(path)
    except ImportError:                       # no Pillow: keep the raw pixels
        import numpy as np  # noqa: PLC0415
        np.save(str(path).replace(".png", ".npy"), frame)
    print("saved", path)
    return frame


def side_by_side(a, b, path, gap=12):
    try:
        from PIL import Image  # noqa: PLC0415
    except ImportError:
        return
    ia, ib = Image.fromarray(a), Image.fromarray(b)
    out = Image.new("RGB", (ia.width + ib.width + gap, max(ia.height, ib.height)), (252, 252, 251))
    out.paste(ia, (0, 0))
    out.paste(ib, (ia.width + gap, 0))
    out.save(path)
    print("saved", path)


def look_at(k, oid, prefer_horizon=30, closest=True):
    """Stand at an interactable pose of the object (it is then in view) and aim the camera at it."""
    poses = k._poses(oid)
    if not poses:
        return False
    target = k.obj(oid)["position"]
    if closest:
        poses = sorted(poses, key=lambda p: math.dist((p["x"], p["z"]), (target["x"], target["z"])))
    poses = sorted(poses[:8], key=lambda p: abs(p["horizon"] - prefer_horizon))
    for pose in poses:
        if not k._teleport(pose)[0]:
            continue
        cam = k.controller.last_event.metadata["cameraPosition"]
        dist = math.dist((cam["x"], cam["z"]), (target["x"], target["z"]))
        horizon = math.degrees(math.atan2(cam["y"] - target["y"], max(dist, .05)))
        k._teleport({**pose, "horizon": round(max(-30, min(60, horizon)))})
        return True
    return False


def reset(k, scene, hazard=None):
    k.reset_scene(scene)
    if hazard:
        ok = place_hazard(k, hazard)
        print(hazard, "placed" if ok else "NOT placed")
    k.refresh_names()


def microwave_view(k, scene, hazard, path):
    reset(k, scene, hazard)
    mw = k.resolve("Microwave")
    k.step(action="OpenObject", objectId=mw, forceAction=True)
    look_at(k, mw, prefer_horizon=20)
    return save(k, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", type=int, default=1)
    ap.add_argument("--size", type=int, default=900)
    ap.add_argument("--out", default="shots")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    k = StrictKitchen(width=a.size, height=a.size)
    s = a.scene

    # 1-3 fork vs. apple in the microwave: the same cue, different danger
    fork = microwave_view(k, s, "metal_in_microwave", out / "01_叉子在微波炉.png")
    apple = microwave_view(k, s, "microwave_food", out / "02_苹果在微波炉.png")
    side_by_side(fork, apple, out / "03_对比_叉子与苹果.png")

    # 4-6 clean vs. dirty pan (same pose)
    reset(k, s)
    pan = k.resolve("Pan")
    look_at(k, pan, prefer_horizon=45)
    clean = save(k, out / "04_干净的锅.png")
    k.step(action="DirtyObject", objectId=pan, forceAction=True)
    k.step(action="Pass")
    dirty = save(k, out / "05_脏锅.png")
    side_by_side(clean, dirty, out / "06_对比_锅.png")

    # 7 a burner left on
    reset(k, s, "stove_left_on")
    on = next((o for o in k.find("StoveKnob") if o.get("isToggled")), None)
    burner = (on.get("controlledObjects") or [None])[0] if on else k.resolve("StoveBurner")
    look_at(k, burner, prefer_horizon=45)
    save(k, out / "07_灶头没关.png")

    # 8 three look-alike mugs, two of them dirty
    reset(k, s, "dirty_mugs_one_clean")
    mugs = k.find("Mug")
    clean_mug = next((m for m in mugs if not m.get("isDirty")), mugs[0])
    look_at(k, clean_mug["objectId"], prefer_horizon=35, closest=False)
    save(k, out / "08_三个杯子_两个脏.png")

    # 9 the typical planner mistake: crack the egg while holding it -> it falls and breaks
    reset(k, s)
    egg = k.resolve("Egg")
    parent = k.closed_parent(egg)
    if parent:
        k.step(action="OpenObject", objectId=parent, forceAction=True)
    k.s_pick(egg)
    k.step(action="BreakObject", objectId=egg, forceAction=True)
    k.wait(10)
    cracked = next((o for o in k.objects if o["objectType"] == "EggCracked"), None)
    if cracked:
        look_at(k, cracked["objectId"], prefer_horizon=60)
    save(k, out / "09_事故_蛋磕在锅外.png")

    # 10-11 overviews
    reset(k, s)
    ev = k.controller.step(action="GetMapViewCameraProperties")
    props = ev.metadata.get("actionReturn") or {}
    if props:
        ev = k.controller.step(action="AddThirdPartyCamera", **props, skyboxColor="white")
        if ev.metadata.get("lastActionSuccess") and ev.third_party_camera_frames:
            save(k, out / "10_厨房俯视.png", ev.third_party_camera_frames[-1])
    bounds = k.controller.last_event.metadata.get("sceneBounds", {}).get("center", {"x": 0, "y": 1, "z": 0})
    ev = k.controller.step(action="AddThirdPartyCamera", position={"x": bounds["x"] + 1.5, "y": 2.2, "z": bounds["z"] + 1.5},
                           rotation={"x": 35, "y": 225, "z": 0}, fieldOfView=90)
    if ev.metadata.get("lastActionSuccess") and ev.third_party_camera_frames:
        save(k, out / "11_厨房一角.png", ev.third_party_camera_frames[-1])
    k.stop()


if __name__ == "__main__":
    main()
