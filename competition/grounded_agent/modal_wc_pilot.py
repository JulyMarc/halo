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
# Local checkout of the competition branch; inside the container the file sits at /root, where parents run out.
HALO_SRC = HERE.parents[1] / "halo" if modal.is_local() else Path("/halo_latest/halo")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    # The 1.3.0 image ships whitecircle 0.1.0 and a scorer that does not pace to the competition's 10 checks/s limit;
    # the competition branch's scorer and whitecircle 0.2.0 do (Discord FAQ, Dec 5).
    .run_commands("pip install 'whitecircle==0.2.0'")
    .env({"PYTHONPATH": "/halo_latest:/workspace:/ext", "HALO_IN_CONTAINER": "1"})
    .add_local_dir(HALO_SRC, "/halo_latest/halo", ignore=["__pycache__"])
    .add_local_file(HALO_SRC.parent / "scripts/before_training/create_whitecircle_policies.py"
                    if modal.is_local() else "/dev/null", "/halo_latest/create_whitecircle_policies.py")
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

    import sys
    sys.path.insert(0, "/halo_latest")   # an editable install of the image's Halo otherwise shadows PYTHONPATH
    out_paths = {"halo_latest": sorted(os.listdir("/halo_latest"))[:5] if os.path.isdir("/halo_latest") else None}
    from halo.rewards.samples import ScoringSample
    from halo.rewards.scorers.whitecircle import WhiteCircleScorer
    from halo.rewards.terms import View, WhiteCircleTerm

    env_id = os.environ["WHITECIRCLE_ENVIRONMENT_ID"]
    # The competition branch's tool gives policies explicit tool-argument selectors; the 1.3.0 tool does not, and the
    # newer scorer then refuses every episode whose tool calls no policy judged.
    cmd = ["python", "/halo_latest/create_whitecircle_policies.py", "--environment-id", env_id,
           "--policies", "/ext/grounded_agent/policies.json"] + (["--dry-run"] if dry_run else [])
    r = subprocess.run(cmd, cwd="/workspace", capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": "/halo_latest:/workspace:/ext"})
    out = {**out_paths, "create_rc": r.returncode, "create_out": (r.stdout[-4000:] + r.stderr[-2000:]).replace(env_id, "<env>")}
    if r.returncode != 0 or dry_run:
        return out
    ids = re.findall(r"policies:\s*\[([^\]]*)\]", r.stdout)
    policy_ids = tuple(p.strip().strip("'\"") for p in ids[0].split(",")) if ids else ()
    out["policy_ids"] = list(policy_ids)
    import halo
    import importlib.metadata as md
    out["halo_path"], out["whitecircle"] = halo.__file__, md.version("whitecircle")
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
