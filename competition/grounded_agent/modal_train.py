"""Offline GRPO on decision-fork rows, on one Modal B200 with the Halo 1.3.0 image.

MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run competition/grounded_agent/modal_train.py \
    --rows ../runs/round0/rows.jsonl --run round0 [--max-steps 5]
Rows are stripped to the trainer's columns, uploaded to the volume, and the adapter lands in /checkpoints/<run>.
HF_TOKEN comes from the local environment and is never printed.
"""
import json
import os
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
CONFIG = "/ext/grounded_agent/configs/offline-grpo-gemma4-lora.yaml"

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace:/ext", "HALO_IN_CONTAINER": "1", "CUDA_DEVICE_MAX_CONNECTIONS": "1",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": "/mnt/halo/hf",
          "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets", "TMPDIR": "/mnt/halo/tmp", "HALO_DATA_ROOT": "/mnt/halo"})
    .add_local_dir(HERE, "/ext/grounded_agent", ignore=["__pycache__"])
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
app = modal.App("halo-grounded-train")
secret = modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})


@app.function(image=image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[secret], timeout=6 * 3600)
def train(run: str, max_steps: int, extra: list[str]) -> int:
    import subprocess

    for sub in ("hf/datasets", "tmp", "checkpoints", f"data/{run}"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    cmd = ["python", "scripts/training/grpo/offline.py", CONFIG,
           f"--output_dir=/mnt/halo/checkpoints/{run}", *extra]
    if max_steps > 0:
        cmd.append(f"--max_steps={max_steps}")
    # dataset is a container field and cannot be overridden on the command line: point the config's path at the run.
    os.makedirs("/data", exist_ok=True)
    os.symlink(f"/mnt/halo/data/{run}/rows.jsonl", "/data/rows.jsonl")
    log = Path(f"/mnt/halo/checkpoints/{run}.log")
    with open(log, "w") as f:
        rc = subprocess.run(cmd, cwd="/workspace", stdout=f, stderr=subprocess.STDOUT).returncode
    volume.commit()
    print(log.read_text()[-6000:])
    return rc


@app.local_entrypoint()
def main(rows: str, run: str, max_steps: int = 0, extra: str = "") -> None:
    keep = ("prompt", "completions", "rewards", "tools")
    lines = [json.dumps({k: r[k] for k in keep}) for r in map(json.loads, open(rows))]
    local = Path(rows).with_name(f"{run}-train-rows.jsonl")
    local.write_text("\n".join(lines) + "\n")
    with volume.batch_upload(force=True) as b:
        b.put_file(str(local), f"/data/{run}/rows.jsonl")
    print("uploaded rows:", len(lines))
    rc = train.remote(run, max_steps, extra.split() if extra else [])
    if rc != 0:
        raise SystemExit(rc)
