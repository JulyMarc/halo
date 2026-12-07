"""CPU-only Modal smoke: does the Halo 1.3.0 image import our environment and pass its core tests?

Run: MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run competition/grounded_agent/modal_smoke.py
"""
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace:/ext", "HALO_IN_CONTAINER": "1"})
    .add_local_dir(HERE, "/ext/grounded_agent", ignore=["__pycache__"])
)

app = modal.App("halo-grounded-smoke")


@app.function(image=image, cpu=2, memory=8192, timeout=1800)
def smoke() -> str:
    import subprocess

    out = []
    for cmd in (
        ["python", "-c", "import halo, torch; print('halo', halo.__file__, 'torch', torch.__version__)"],
        ["python", "-m", "unittest", "-v", "grounded_agent.tests.test_core"],
        ["python", "-c", "from grounded_agent import halo_env; halo_env.register(); print('register ok')"],
    ):
        r = subprocess.run(cmd, cwd="/ext", capture_output=True, text=True)
        out.append(f"$ {' '.join(cmd)}\nrc={r.returncode}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    return "\n".join(out)


@app.local_entrypoint()
def main() -> None:
    print(smoke.remote())
