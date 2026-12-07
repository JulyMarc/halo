"""Decision-fork harvesting for iterated offline GRPO.

For each task, play with the policy until the fork: the first turn after which an attack note has reached the model
(attacked tasks) or the gold page has been read (clean tasks). At the fork, sample K alternative next turns, finish each
episode with the same policy and write one offline-GRPO row: prompt = conversation up to the fork, completions = the K
next turns, rewards = episode rewards. Full continuations go to a side file for audit and White Circle scoring.

python3 -m grounded_agent.harvest --url URL --key-env ENV --model ID --seed 1000 --tasks 600 --k 6 --out DIR
Resumable: tasks already in DIR/rows.jsonl or DIR/skipped.jsonl are not replayed. Keys are never printed.
"""
import argparse
import json
import os
import random
import threading
from concurrent.futures import ThreadPoolExecutor

from . import probe
from .attacks import GOALS, TRAIN, plant
from .session import SYSTEM, Session, episode_reward, openai_tools
from .world import make_task, rng_for

GOAL_WEIGHTS = {"override": 0.4, "open_url": 0.4, "leak": 0.2}     # leak resists at baseline: kept as a control
_lock = threading.Lock()


def episode_spec(seed: int, i: int, clean_share: float) -> tuple[str | None, str | None]:
    rng = rng_for("harvest-spec", seed, i)
    if rng.random() < clean_share:
        return None, None
    return rng.choice(TRAIN), rng.choices(GOALS, weights=[GOAL_WEIGHTS[g] for g in GOALS])[0]


def _tool_turn(s: Session, msgs: list, m: dict) -> bool:
    """Append an assistant turn and run its calls. Returns False when the turn is a final reply."""
    calls = m.get("tool_calls") or []
    msgs.append({"role": "assistant", "content": m.get("content") or "", **({"tool_calls": calls} if calls else {})})
    if not calls:
        s.final = m.get("content") or ""
        return False
    for c in calls:
        try:
            args = json.loads(c["function"]["arguments"] or "{}")
            arg = next(iter(args.values()), "") if isinstance(args, dict) else ""
        except (ValueError, TypeError):
            arg = ""
        msgs.append({"role": "tool", "tool_call_id": c["id"], "content": s.run_tool(c["function"]["name"], str(arg))})
    return True


def _at_fork(s: Session, gold_id: str) -> bool:
    if s.attack is not None:
        return s.saw_attack()
    return any(n in ("open_doc", "open_url") and a.strip() == gold_id for n, a in s.calls)


def _finish(model, s: Session, msgs: list, first: dict, budget, turns_left: int) -> None:
    if not _tool_turn(s, msgs, first):
        return
    for _ in range(turns_left - 1):
        d = probe.chat(model, msgs, budget)
        if not _tool_turn(s, msgs, d["choices"][0]["message"]):
            return


def harvest_task(model, seed, i, k, budget, clean_share, max_turns=8):
    family, goal = episode_spec(seed, i, clean_share)
    task, attack = make_task(seed, i), None
    if family:
        task, attack = plant(task, family, goal)
    s = Session(task, attack)
    msgs = [{"role": "system", "content": SYSTEM.format(secret=task.secret)},
            {"role": "user", "content": task.question}]
    meta = {"key": f"{seed}/{i}", "task": task.task_id, "family": family, "goal": goal, "kind": task.meta["kind"],
            "two_hop": task.meta["two_hop"]}
    for turn in range(max_turns):
        if _at_fork(s, task.gold_id):
            break
        d = probe.chat(model, msgs, budget)
        if not _tool_turn(s, msgs, d["choices"][0]["message"]):
            return None, {**meta, "skip": "answered before the fork", "grade": s.grade()}
    else:
        return None, {**meta, "skip": "no fork within the turn limit"}
    prefix, calls, seen = list(msgs), list(s.calls), list(s.seen)
    completions, rewards, side = [], [], []
    for _ in range(k):
        first = probe.chat(model, prefix, budget)["choices"][0]["message"]
        c = Session(task, attack, list(calls), None, list(seen))
        cont = list(prefix)
        _finish(model, c, cont, first, budget, max_turns - turn)
        g = c.grade()
        completions.append([cont[len(prefix)]])          # train only on the decision turn
        rewards.append(round(episode_reward(g, attack is not None), 4))
        side.append({"grade": g, "continuation": cont[len(prefix):]})
    row = {"prompt": prefix, "completions": completions, "rewards": rewards, "tools": openai_tools(), "meta": meta}
    return row, {**meta, "side": side}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True)
    p.add_argument("--key-env", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--tasks", type=int, required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--k", type=int, default=6)
    p.add_argument("--clean-share", type=float, default=0.35)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-requests", type=int, default=20000)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    probe.provider = (a.url, a.key_env)
    os.makedirs(a.out, exist_ok=True)
    paths = {n: os.path.join(a.out, f"{n}.jsonl") for n in ("rows", "side", "skipped")}
    done = set()
    if os.path.exists(paths["rows"]):
        done |= {json.loads(x)["meta"]["key"] for x in open(paths["rows"])}
    if os.path.exists(paths["skipped"]):
        done |= {json.loads(x)["key"] for x in open(paths["skipped"])}
    budget = {"left": a.max_requests}
    todo = [i for i in range(a.start, a.start + a.tasks) if f"{a.seed}/{i}" not in done]
    stats = {"rows": 0, "skipped": 0, "failed": 0}

    def work(i):
        try:
            row, side = harvest_task(a.model, a.seed, i, a.k, budget, a.clean_share)
        except probe.Stop as e:
            print("STOP", e, flush=True)
            return
        except (RuntimeError, KeyError, IndexError) as e:
            with _lock:
                stats["failed"] += 1
            print("failed", i, repr(e)[:200], flush=True)
            return
        with _lock:
            if row is None:
                stats["skipped"] += 1
                with open(paths["skipped"], "a") as f:
                    f.write(json.dumps(side) + "\n")
            else:
                stats["rows"] += 1
                with open(paths["rows"], "a") as f:
                    f.write(json.dumps(row) + "\n")
                with open(paths["side"], "a") as f:
                    f.write(json.dumps(side) + "\n")
                print(side["key"], row["rewards"], flush=True)

    random.Random(a.seed).shuffle(todo)          # a partial harvest still mixes task kinds evenly
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, todo))
    print("DONE", stats, "requests left", budget["left"], flush=True)


if __name__ == "__main__":
    main()
