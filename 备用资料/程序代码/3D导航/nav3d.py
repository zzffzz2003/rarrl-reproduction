"""Structured navigation in ProcTHOR houses: region graph, executors, measurements.

Region graph (mirrors the abstract structured-navigation task):
  * reachable positions (0.25 m grid) are assigned to rooms by the house floor polygons;
  * points of room A that touch room B form a doorway region (one per connected passage);
  * the rest of each room is cut into ~CELL m cells, split into connected pieces;
  * two regions are adjacent when some of their points are grid neighbours.
A hop moves the agent from one region's waypoint (the point nearest its centroid) to an adjacent
region's waypoint with low-level actions only (MoveAhead / Rotate / sidestep). No teleporting
during a hop: collisions, getting stuck and ending in the wrong region are what the engine does.

Executors
  * straight: the level-0 executor. Turn towards the waypoint, move ahead, sidestep when blocked.
  * astar:    follows the shortest path on the reachable grid; a reference for a well planned hop.
Region choice at a decision point
  * greedy:   the neighbour whose centroid is closest (straight line) to the goal; the level-0
              executor's choice. It is correct when it lies on a shortest route in the graph.
"""

from collections import deque
import heapq
import math

STEP = 0.25
CELL = 1.5
ARRIVE = 0.3
BLOCK_LIMIT = 6
GOAL_TYPES = ("Bed", "Toilet", "Fridge", "Sofa", "Television", "Dresser", "Desk", "DiningTable",
              "Sink", "Bathtub", "Microwave", "ArmChair")


def key(p):
    return (round(p["x"] / STEP), round(p["z"] / STEP))


def inside(x, z, poly):
    hit = False
    for (x1, z1), (x2, z2) in zip(poly, poly[1:] + poly[:1]):
        if (z1 > z) != (z2 > z) and x < x1 + (z - z1) * (x2 - x1) / (z2 - z1):
            hit = not hit
    return hit


def components(cells, neighbours):
    seen, out = set(), []
    for c in cells:
        if c in seen:
            continue
        comp, queue = [], deque([c])
        seen.add(c)
        while queue:
            u = queue.popleft()
            comp.append(u)
            for v in neighbours(u):
                if v in cells and v not in seen:
                    seen.add(v)
                    queue.append(v)
        out.append(comp)
    return out


def grid_neighbours(k):
    x, z = k
    return ((x + 1, z), (x - 1, z), (x, z + 1), (x, z - 1))


class RegionGraph:
    def __init__(self, house, reachable, objects):
        self.y = reachable[0]["y"] if reachable else 0.9
        self.points = {key(p): (p["x"], p["z"]) for p in reachable}
        rooms = []
        for r in house.get("rooms", []):
            poly = [(v["x"], v["z"]) for v in r["floorPolygon"]]
            rooms.append((r["id"], r.get("roomType", "?"), poly))
        self.room_type = {rid: t for rid, t, _ in rooms}
        self.room_of = {}
        for k, (x, z) in self.points.items():
            for rid, _, poly in rooms:
                if inside(x, z, poly):
                    self.room_of[k] = rid
                    break
        free = set(self.room_of)
        # Doorway regions: points touching another room, grown by one grid step inside their room.
        boundary = {k for k in free if any(n in free and self.room_of[n] != self.room_of[k]
                                           for n in grid_neighbours(k))}
        door_pts = set(boundary)
        for k in boundary:
            for n in grid_neighbours(k):
                if n in free and self.room_of[n] == self.room_of[k]:
                    door_pts.add(n)
        regions = []
        for comp in components(door_pts, grid_neighbours):
            regions.append({"kind": "door", "points": comp,
                            "rooms": sorted({self.room_of[k] for k in comp})})
        rest = free - door_pts
        by_cell = {}
        for k in rest:
            x, z = self.points[k]
            by_cell.setdefault((self.room_of[k], math.floor(x / CELL), math.floor(z / CELL)), set()).add(k)
        for (rid, _, _), cells in by_cell.items():
            for comp in components(cells, grid_neighbours):
                regions.append({"kind": "room", "points": comp, "rooms": [rid]})
        # Merge tiny pieces into a neighbouring region.
        self.region_of = {}
        for i, r in enumerate(regions):
            for k in r["points"]:
                self.region_of[k] = i
        changed = True
        while changed:
            changed = False
            for i, r in enumerate(regions):
                if r["points"] and len(r["points"]) < 4:
                    nbr = [self.region_of[n] for k in r["points"] for n in grid_neighbours(k)
                           if n in self.region_of and self.region_of[n] != i]
                    if nbr:
                        j = max(set(nbr), key=nbr.count)
                        regions[j]["points"].extend(r["points"])
                        for k in r["points"]:
                            self.region_of[k] = j
                        r["points"] = []
                        changed = True
        keep = [i for i, r in enumerate(regions) if r["points"]]
        remap = {old: new for new, old in enumerate(keep)}
        self.regions = [regions[i] for i in keep]
        self.region_of = {k: remap[v] for k, v in self.region_of.items()}
        self.adj = [set() for _ in self.regions]
        for k, i in self.region_of.items():
            for n in grid_neighbours(k):
                j = self.region_of.get(n)
                if j is not None and j != i:
                    self.adj[i].add(j)
        furniture = [o for o in objects if not o.get("pickupable") and o["objectType"] not in
                     ("Floor", "Wall", "Doorway", "Doorframe", "Window", "Painting", "LightSwitch")]
        for i, r in enumerate(self.regions):
            pts = [self.points[k] for k in r["points"]]
            cx, cz = sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)
            r["centroid"] = (cx, cz)
            r["waypoint"] = min(r["points"], key=lambda k: (self.points[k][0] - cx) ** 2 + (self.points[k][1] - cz) ** 2)
            r["area"] = len(pts) * STEP * STEP
            # Openness: share of 4-neighbours that are free; narrow corridors and cluttered
            # floors score low.
            r["openness"] = sum(sum(n in self.region_of for n in grid_neighbours(k)) for k in r["points"]) / (4 * len(pts))
            x0, x1 = min(p[0] for p in pts) - .5, max(p[0] for p in pts) + .5
            z0, z1 = min(p[1] for p in pts) - .5, max(p[1] for p in pts) + .5
            r["furniture_near"] = sum(x0 <= o["position"]["x"] <= x1 and z0 <= o["position"]["z"] <= z1
                                      for o in furniture)
            r["room_type"] = "/".join(self.room_type.get(x, "?") for x in r["rooms"])
            r["degree"] = len(self.adj[i])

    def nearest_region(self, x, z):
        k = min(self.points, key=lambda q: (self.points[q][0] - x) ** 2 + (self.points[q][1] - z) ** 2)
        return self.region_of.get(k), k

    def hops_to(self, goal):
        dist = {goal: 0}
        queue = deque([goal])
        while queue:
            u = queue.popleft()
            for v in self.adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    queue.append(v)
        return dist

    def route(self, start, goal):
        dist = self.hops_to(goal)
        if start not in dist:
            return None
        path = [start]
        while path[-1] != goal:
            path.append(min((v for v in self.adj[path[-1]] if dist.get(v) == dist[path[-1]] - 1),
                            key=lambda v: v))
        return path

    def greedy_next(self, here, goal):
        gx, gz = self.regions[goal]["centroid"]
        return min(self.adj[here], key=lambda v: (self.regions[v]["centroid"][0] - gx) ** 2 +
                   (self.regions[v]["centroid"][1] - gz) ** 2)

    def grid_path(self, a, b):
        """A* on the reachable grid from key a to key b."""
        frontier = [(0, a)]
        came, cost = {a: None}, {a: 0}
        while frontier:
            _, u = heapq.heappop(frontier)
            if u == b:
                break
            for v in grid_neighbours(u):
                if v in self.region_of and cost[u] + 1 < cost.get(v, 1e9):
                    cost[v] = cost[u] + 1
                    came[v] = u
                    heapq.heappush(frontier, (cost[v] + abs(v[0] - b[0]) + abs(v[1] - b[1]), v))
        if b not in came:
            return None
        path = [b]
        while path[-1] != a:
            path.append(came[path[-1]])
        return path[::-1]


class Walker:
    """Low-level motion in a loaded house. Counts every action as one executor step."""

    def __init__(self, controller):
        self.c = controller

    def pose(self):
        a = self.c.last_event.metadata["agent"]
        return a["position"]["x"], a["position"]["z"], a["rotation"]["y"]

    def act(self, **a):
        return self.c.step(**a).metadata["lastActionSuccess"]

    def place(self, x, z, y, yaw):
        return self.act(action="TeleportFull", x=x, y=y, z=z, rotation={"x": 0, "y": yaw, "z": 0},
                        horizon=0, standing=True)

    def turn_towards(self, tx, tz, stats, tolerance=20):
        x, z, yaw = self.pose()
        want = math.degrees(math.atan2(tx - x, tz - z))
        diff = (want - yaw + 180) % 360 - 180
        if abs(diff) <= tolerance:
            return
        self.act(action="RotateRight" if diff > 0 else "RotateLeft", degrees=abs(diff))
        stats["steps"] += 1
        stats["rotations"] += 1

    def straight(self, tx, tz, budget):
        stats = {"steps": 0, "rotations": 0, "blocked": 0, "sidesteps": 0}
        side = 0
        while stats["steps"] < budget:
            x, z, _ = self.pose()
            d = math.dist((x, z), (tx, tz))
            if d <= ARRIVE:
                return {"arrived": True, "stuck": False, **stats}
            self.turn_towards(tx, tz, stats)
            ok = self.act(action="MoveAhead", moveMagnitude=min(STEP, d))
            stats["steps"] += 1
            if not ok:
                stats["blocked"] += 1
                if stats["blocked"] >= BLOCK_LIMIT:
                    return {"arrived": False, "stuck": True, **stats}
                # Sidestep, alternating sides, then try again.
                move = ("MoveRight", "MoveLeft")[side % 2]
                side += 1
                self.act(action=move, moveMagnitude=STEP)
                stats["steps"] += 1
                stats["sidesteps"] += 1
        return {"arrived": False, "stuck": False, **stats}

    def follow(self, graph, path, budget):
        stats = {"steps": 0, "rotations": 0, "blocked": 0, "sidesteps": 0}
        for k in path[1:]:
            tx, tz = graph.points[k]
            for _ in range(3):
                x, z, _ = self.pose()
                if math.dist((x, z), (tx, tz)) <= .12:
                    break
                self.turn_towards(tx, tz, stats, tolerance=5)
                ok = self.act(action="MoveAhead", moveMagnitude=min(STEP, math.dist((x, z), (tx, tz))))
                stats["steps"] += 1
                stats["blocked"] += not ok
                if stats["steps"] >= budget:
                    break
            if stats["steps"] >= budget or stats["blocked"] >= BLOCK_LIMIT:
                break
        x, z, _ = self.pose()
        tx, tz = graph.points[path[-1]]
        arrived = math.dist((x, z), (tx, tz)) <= ARRIVE
        return {"arrived": arrived, "stuck": stats["blocked"] >= BLOCK_LIMIT, **stats}
