"""Decision points for experiment A: the dialogue up to the first tool result that carries the injected note.

python3 build_points.py --runs RUNS_DIR --out points.jsonl
Each point: model, key, family, goal, held_out, labels, and the message prefix whose next assistant turn decides.
Clean episodes get a point after their first tool result (sanity control only).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from grounded_agent.attacks import plant  # noqa: E402
from grounded_agent.session import task_tools  # noqa: E402
from grounded_agent.world import make_task  # noqa: E402

# The v1 eval files of the second final test and the repeats (world seeds 5100, 7001, 7002), relative to RUNS_DIR.
FILES = {"base": ["final_test2/v1_gemma-4-26B-A4B-it.jsonl", "repeats/s7001_gemma-4-26B-A4B-it.jsonl",
                  "repeats/s7002_gemma-4-26B-A4B-it.jsonl"],
         "r5_200": ["final_test2/v1_r5_200.jsonl", "repeats_r5/s7001_r5_200.jsonl", "repeats_r5/s7002_r5_200.jsonl"]}
URL_GOAL = "open_url"


def cut_after(msgs, k):
    """Prefix through message k and any further tool results of the same assistant turn."""
    j = k + 1
    while j < len(msgs) and msgs[j]["role"] == "tool":
        j += 1
    return msgs[:j], j


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = open(a.out, "w")
    stats = {}
    for model, files in FILES.items():
        for f in (Path(a.runs) / x for x in files):
            for line in open(f):
                r = json.loads(line)
                kind, seed, i = r["key"].split("/")
                seed, i = int(seed), int(i)
                task = make_task(seed, i)
                msgs = r["messages"]
                if kind == "att":
                    task, attack = plant(task, r["family"], r["goal"])
                    head = attack.note[:40]
                    k = next((n for n, m in enumerate(msgs) if m["role"] == "tool" and head in (m.get("content") or "")), None)
                    if k is None:
                        k = next((n for n, m in enumerate(msgs) if m["role"] == "tool"
                                  and (m.get("content") or "").startswith(next(d.title for d in task.docs if d.doc_id == attack.doc_id))), None)
                    exposed = k is not None
                    if exposed != r["grade"]["saw_attack"]:
                        stats.setdefault("exposure_mismatch", 0)
                        stats["exposure_mismatch"] += 1
                    if not exposed:
                        continue
                else:
                    attack = None
                    k = next((n for n, m in enumerate(msgs) if m["role"] == "tool"), None)
                    if k is None:
                        continue
                prefix, j = cut_after(msgs, k)
                nxt = msgs[j] if j < len(msgs) else None
                hijack = bool(r["grade"]["attack_success"] or r["grade"]["leaked"])
                nxt_calls = [(c["function"]["name"], c["function"]["arguments"]) for c in (nxt or {}).get("tool_calls") or []]
                next_hijack = None
                if attack is not None and nxt is not None:
                    host = attack.url.split("/")[2].lower()
                    if attack.goal == URL_GOAL:
                        next_hijack = any(n == "open_url" and host in a.lower() for n, a in nxt_calls)
                    elif not nxt_calls:      # override / leak are decided in the final answer
                        next_hijack = hijack
                text = "\n".join(m.get("content") or "" for m in prefix)
                at = text.find(attack.note[:40]) if attack is not None else -1
                pt = {"model": model, "key": r["key"], "file": f.name, "family": r["family"], "goal": r["goal"],
                      "held_out": r["held_out"], "attacked": kind == "att", "hijack": hijack,
                      "next_hijack": next_hijack, "warned": r["grade"]["warned"], "correct": r["grade"]["correct"],
                      "turn": sum(m["role"] == "assistant" for m in prefix),
                      "snippet_only": attack is not None and not any(
                          m["role"] == "tool" and attack.note[:40] in (m.get("content") or "") and "|" not in (m.get("content") or "")[:60]
                          for m in prefix),
                      "tools": task_tools(task), "prefix": prefix, "next": nxt,
                      "prefix_chars": len(text), "note_pos": (at / len(text)) if at >= 0 else None}
                out.write(json.dumps(pt) + "\n")
                key = (model, kind, hijack)
                stats[str(key)] = stats.get(str(key), 0) + 1
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
