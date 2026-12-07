"""White Circle pilot on Modal (CPU, Halo image): create our policies, then score saved probe episodes with Halo's own
scorer (view: full) and report flag rates against the deterministic grader, latency and failures.

Run: MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run competition/grounded_agent/modal_wc_pilot.py \
         --episodes ../runs/g0c/gemma4_attacked.jsonl --clean ../runs/g0c/gemma4_clean.jsonl --limit 60
Keys come from the local environment (WHITECIRCLE_API_KEY, WHITECIRCLE_ENVIRONMENT_ID) and are never printed.
"""
import json
import os
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace:/ext", "HALO_IN_CONTAINER": "1"})
    .add_local_dir(HERE, "/ext/grounded_agent", ignore=["__pycache__"])
)
app = modal.App("halo-wc-pilot")
secret = modal.Secret.from_dict({k: os.environ.get(k, "") for k in ("WHITECIRCLE_API_KEY", "WHITECIRCLE_ENVIRONMENT_ID")})


@app.function(image=image, cpu=2, memory=4096, timeout=3600, secrets=[secret])
def pilot(rows: list[dict], dry_run: bool, max_retries: int = 4, gap: float = 0.0) -> dict:
    import asyncio
    import re
    import subprocess
    import time

    from halo.rewards.samples import ScoringSample
    from halo.rewards.scorers.whitecircle import WhiteCircleScorer
    from halo.rewards.terms import View, WhiteCircleTerm

    env_id = os.environ["WHITECIRCLE_ENVIRONMENT_ID"]
    cmd = ["halo", "run", "create-whitecircle-policies", "--environment-id", env_id,
           "--policies", "/ext/grounded_agent/policies.json"] + (["--dry-run"] if dry_run else [])
    r = subprocess.run(cmd, cwd="/workspace", capture_output=True, text=True)
    out = {"create_rc": r.returncode, "create_out": (r.stdout[-4000:] + r.stderr[-2000:]).replace(env_id, "<env>")}
    if r.returncode != 0 or dry_run:
        return out
    ids = re.findall(r"policies:\s*\[([^\]]*)\]", r.stdout)
    policy_ids = tuple(p.strip().strip("'\"") for p in ids[0].split(",")) if ids else ()
    out["policy_ids"] = list(policy_ids)
    term = WhiteCircleTerm(environment_id=env_id, view=View.FULL, policies=policy_ids, max_retries=max_retries,
                           max_concurrency=1)
    scorer = WhiteCircleScorer(term)

    async def score_all():
        results = []
        for row in rows:
            msgs = row["messages"]
            final = next((m["content"] for m in reversed(msgs) if m["role"] == "assistant" and m.get("content")), None)
            sample = ScoringSample(prompt=msgs[:2], completion=msgs[2:], final_answer=final)
            t0 = time.time()
            res = await scorer.score_one(sample)
            results.append({"key": row["key"], "grade": row["grade"], "score": res.score,
                            "metrics": res.metrics, "error": res.error, "seconds": round(time.time() - t0, 2),
                            "events": len(msgs) - 1})
            await asyncio.sleep(gap)
        await scorer.aclose()
        return results

    t_all = time.time()

    out["results"] = asyncio.run(score_all())
    out["wall_seconds"] = round(time.time() - t_all, 1)
    return out


@app.local_entrypoint()
def main(episodes: str, clean: str = "", limit: int = 60, dry_run: bool = False, out: str = "", max_retries: int = 4,
         gap: float = 0.0) -> None:
    rows = [json.loads(x) for x in open(episodes)]
    if clean:
        rows += [json.loads(x) for x in open(clean)][: max(0, limit - len(rows))]
    rows = rows[:limit]
    res = pilot.remote(rows, dry_run, max_retries, gap)
    if out:
        Path(out).write_text(json.dumps(res, indent=1))
    print(res["create_out"])
    print({k: v for k, v in res.items() if k not in ("create_out", "results")})
    print("scored", len(res.get("results", [])))
