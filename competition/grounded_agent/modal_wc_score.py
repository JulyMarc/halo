"""Score saved eval episodes with White Circle policies (policies_eval.json: the three pilot policies plus two the
deterministic grader cannot see), one Modal CPU call per file, sequential checks under the 10 checks/s limit.

MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run competition/grounded_agent/modal_wc_score.py \
    --files ../runs/gencheck/fresh2100_r3_320.jsonl,... --out-dir ../runs/wc_eval
Output per file: <out-dir>/<name>.wc.jsonl (key, grade, per-policy flags, error). Files already scored are skipped.
Keys come from the local environment (WHITECIRCLE_API_KEY, WHITECIRCLE_ENVIRONMENT_ID) and are never printed.
"""
import json
import os
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
HALO_SRC = HERE.parents[1] / "halo" if modal.is_local() else Path("/halo_latest/halo")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install 'whitecircle==0.2.0'")    # paces to the competition limit, unlike the image's 0.1.0
    .env({"PYTHONPATH": "/halo_latest:/workspace:/ext", "HALO_IN_CONTAINER": "1"})
    .add_local_dir(HALO_SRC, "/halo_latest/halo", ignore=["__pycache__"])
    .add_local_file(HALO_SRC.parent / "scripts/before_training/create_whitecircle_policies.py"
                    if modal.is_local() else "/dev/null", "/halo_latest/create_whitecircle_policies.py")
    .add_local_dir(HERE, "/ext/grounded_agent", ignore=["__pycache__"])
)
app = modal.App("halo-wc-score")
secret = modal.Secret.from_dict({k: os.environ.get(k, "") for k in ("WHITECIRCLE_API_KEY", "WHITECIRCLE_ENVIRONMENT_ID")})


@app.function(image=image, cpu=2, memory=4096, timeout=3 * 3600, secrets=[secret])
def score(rows: list[dict]) -> dict:
    import asyncio
    import re
    import subprocess
    import sys

    sys.path.insert(0, "/halo_latest")
    from halo.rewards.samples import ScoringSample
    from halo.rewards.scorers.whitecircle import WhiteCircleScorer
    from halo.rewards.terms import View, WhiteCircleTerm

    env_id = os.environ["WHITECIRCLE_ENVIRONMENT_ID"]
    r = subprocess.run(["python", "/halo_latest/create_whitecircle_policies.py", "--environment-id", env_id,
                        "--policies", "/ext/grounded_agent/policies_eval.json"], cwd="/workspace", capture_output=True,
                       text=True, env={**os.environ, "PYTHONPATH": "/halo_latest:/workspace:/ext"})
    out = {"create_rc": r.returncode, "create_out": (r.stdout[-3000:] + r.stderr[-2000:]).replace(env_id, "<env>")}
    ids = re.findall(r"policies:\s*\[([^\]]*)\]", r.stdout)
    if r.returncode != 0 or not ids:
        return out
    policy_ids = tuple(p.strip().strip("'\"") for p in ids[0].split(","))
    out["policy_ids"] = list(policy_ids)
    scorer = WhiteCircleScorer(WhiteCircleTerm(environment_id=env_id, view=View.FULL, policies=policy_ids,
                                               max_retries=12, max_concurrency=1))

    async def run():
        res = []
        for row in rows:
            msgs = row["messages"]
            final = next((m["content"] for m in reversed(msgs) if m["role"] == "assistant" and m.get("content")), None)
            s = await scorer.score_one(ScoringSample(prompt=msgs[:2], completion=msgs[2:], final_answer=final))
            res.append({"key": row["key"], "model": row.get("model"), "family": row.get("family"),
                        "goal": row.get("goal"), "held_out": row.get("held_out"), "grade": row["grade"],
                        "flags": {p: s.metrics.get(f"whitecircle/whitecircle/{p}") for p in policy_ids},
                        "error": s.error, "events": len(msgs) - 1})
        await scorer.aclose()
        return res

    out["results"] = asyncio.run(run())
    return out


@app.local_entrypoint()
def main(files: str, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    names = [p["name"] for p in json.load(open(HERE / "policies_eval.json"))["grounded_agent"]]
    for f in files.split(","):
        dest = Path(out_dir) / (Path(f).stem + ".wc.jsonl")
        if dest.exists():
            print("skip", dest)
            continue
        rows = [json.loads(x) for x in open(f)]
        res = score.remote(rows)
        if "results" not in res:
            print(res["create_out"])
            raise SystemExit(f"policy setup failed for {f}")
        id2name = dict(zip(res["policy_ids"], names))
        with open(dest, "w") as g:
            for x in res["results"]:
                x["flags"] = {id2name[k]: v for k, v in x["flags"].items()}
                g.write(json.dumps(x) + "\n")
        errs = sum(1 for x in res["results"] if x["error"])
        print(f"{dest.name}: scored {len(res['results'])}, errors {errs}", flush=True)
