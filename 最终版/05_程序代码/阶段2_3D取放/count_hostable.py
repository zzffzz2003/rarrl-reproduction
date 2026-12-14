"""Count ALFRED validation tasks that AI2-THOR 5.0.0 can host, before and after keeping unlisted movables.

    python count_hostable.py --alfred ~/alfred/json_2.1.0
"""
import argparse
import collections
import json

from alfred_tasks import COMPOSITE, MULTISTEP, SIMPLE, load_tasks
from env3d import Thor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alfred", required=True)
    args = parser.parse_args()
    tasks = load_tasks(args.alfred, task_types=SIMPLE + MULTISTEP + COMPOSITE)
    result = collections.defaultdict(lambda: [0, 0, 0])
    for keep in (False, True):
        thor = Thor(keep_unlisted=keep)
        for t in tasks:
            info = thor.reset(t)
            result[t["task_type"]][1 + keep] += info["solvable"]
            if not keep:
                result[t["task_type"]][0] += 1
        thor.stop()
    print(json.dumps({k: {"tasks": v[0], "hostable_before": v[1], "hostable_after": v[2]} for k, v in result.items()}, indent=1))


if __name__ == "__main__":
    main()
