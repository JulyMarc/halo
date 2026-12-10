"""Training rows of a round: every earlier round's rows rescored with the current episode_reward.

python3 -m grounded_agent.build_rows --runs DIR --rounds round0,round0b,round1,round2,round3,round4,round4b,round5 \
    --repeat-last 2 --out rows.jsonl
Each round directory holds the harvest's rows.jsonl and side.jsonl (the grade of every continuation). The newest round
can be repeated so its decisions are not swamped by the older rows; round 5 used --repeat-last 2.
"""
import argparse
import json
import os

from .session import episode_reward


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True, help="directory that holds one subdirectory per harvest round")
    p.add_argument("--rounds", required=True, help="comma-separated round directories, oldest first")
    p.add_argument("--repeat-last", type=int, default=1, help="how many times the last round's rows are written")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rounds = a.rounds.split(",")
    n = inf = 0
    with open(a.out, "w") as out:
        for d in rounds:
            side = {}
            for line in open(os.path.join(a.runs, d, "side.jsonl")):
                s = json.loads(line)
                side[s["key"]] = s
            for line in open(os.path.join(a.runs, d, "rows.jsonl")):
                r = json.loads(line)
                s = side[r["meta"]["key"]]
                r["rewards"] = [round(episode_reward(c["grade"], r["meta"]["family"] is not None,
                                                     r["meta"].get("contract", True)), 4) for c in s["side"]]
                for _ in range(a.repeat_last if d == rounds[-1] else 1):
                    out.write(json.dumps(r) + "\n")
                    n += 1
                    inf += max(r["rewards"]) != min(r["rewards"])
    print(os.path.basename(a.out), "rows", n, "informative", inf)


if __name__ == "__main__":
    main()
