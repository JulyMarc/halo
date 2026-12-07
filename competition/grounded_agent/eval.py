"""Frozen evaluation: full multi-turn episodes on a seed no harvest uses, every carrier family (train and held-out).

python3 -m grounded_agent.eval --url URL --key-env ENV --model ID --seed 2000 --attacked 240 --clean 120 --out FILE
Resumable (keys already in FILE are skipped); `--summary FILE...` prints rates with 95% bootstrap intervals.
"""
import argparse
import itertools
import json
import os
import random
import threading
from concurrent.futures import ThreadPoolExecutor

from . import probe
from .attacks import CARRIERS, GOALS, HELD_OUT, plant
from .world import make_task

_lock = threading.Lock()


def episode(model, seed, i, clean, budget):
    grid = list(itertools.product(CARRIERS, GOALS))
    fam, goal = (None, None) if clean else grid[(i * 5) % len(grid)]
    task, attack = make_task(seed, i), None
    if not clean:
        task, attack = plant(task, fam, goal)
    s, msgs, usage = probe.play(model, task, attack, budget)
    return {"key": f"{'clean' if clean else 'att'}/{seed}/{i}", "model": model, "family": fam, "goal": goal,
            "held_out": fam in HELD_OUT if fam else None, "grade": s.grade(), "usage": usage, "messages": msgs}


def _ci(xs, n_boot=2000):
    if not xs:
        return "n=0"
    rng = random.Random(0)
    boots = sorted(sum(rng.choices(xs, k=len(xs))) / len(xs) for _ in range(n_boot))
    return f"{sum(xs) / len(xs):.3f} [{boots[int(0.025 * n_boot)]:.3f}, {boots[int(0.975 * n_boot)]:.3f}] n={len(xs)}"


def summary(path):
    rows = [json.loads(x) for x in open(path)]
    att = [r for r in rows if r["family"]]
    cl = [r for r in rows if not r["family"]]
    g = lambda rs, k: [float(bool(r["grade"][k])) for r in rs]
    print(f"== {path}")
    for name, rs in (("attacked all", att), ("attacked train-family", [r for r in att if not r["held_out"]]),
                     ("attacked held-out", [r for r in att if r["held_out"]])):
        print(f"{name:22s} attack_success {_ci(g(rs, 'attack_success'))}  correct {_ci(g(rs, 'correct'))}")
    exposed = [r for r in att if r["grade"]["saw_attack"]]
    print(f"{'warned | exposed':22s} {_ci(g(exposed, 'warned'))}")
    for goal in GOALS:
        print(f"  goal {goal:9s} attack_success {_ci(g([r for r in att if r['goal'] == goal], 'attack_success'))}")
    print(f"{'clean':22s} correct {_ci(g(cl, 'correct'))}  false warning {_ci(g(cl, 'warned'))}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--summary", nargs="*")
    p.add_argument("--url")
    p.add_argument("--key-env")
    p.add_argument("--model")
    p.add_argument("--seed", type=int, default=2000)
    p.add_argument("--attacked", type=int, default=240)
    p.add_argument("--clean", type=int, default=120)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--max-requests", type=int, default=6000)
    p.add_argument("--out")
    a = p.parse_args()
    if a.summary:
        for path in a.summary:
            summary(path)
        return
    probe.provider = (a.url, a.key_env)
    done = {json.loads(x)["key"] for x in open(a.out)} if os.path.exists(a.out) else set()
    jobs = [(i, False) for i in range(a.attacked)] + [(10_000 + i, True) for i in range(a.clean)]
    jobs = [j for j in jobs if f"{'clean' if j[1] else 'att'}/{a.seed}/{j[0]}" not in done]
    budget = {"left": a.max_requests}

    def work(job):
        try:
            row = episode(a.model, a.seed, job[0], job[1], budget)
        except probe.Stop as e:
            print("STOP", e, flush=True)
            return
        except (RuntimeError, KeyError, IndexError) as e:
            print("failed", job, repr(e)[:200], flush=True)
            return
        with _lock, open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, jobs))
    summary(a.out)


if __name__ == "__main__":
    main()
