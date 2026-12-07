"""OpenAI-compatible vLLM server on Modal serving base Gemma 4 and our LoRA adapters side by side.

MODAL_IMAGE_BUILDER_VERSION=2025.06 SERVE_ADAPTERS="tuned=/mnt/halo/checkpoints/round0/checkpoint-40" \
    modal serve competition/grounded_agent/modal_serve.py
Model names: "google/gemma-4-26B-A4B-it" (base) and each adapter's name. The API key is VLLM_API_KEY from the local
environment, never printed; the endpoint URL is printed by `modal serve`.
"""
import os
import subprocess

import modal

MODEL = "google/gemma-4-26B-A4B-it"
VLLM_PYTHONPATH = "/opt/vllm_patches:/opt/nccl_compat"   # the image's own PYTHONPATH (Dockerfile.vllm)
ADAPTERS = os.environ.get("SERVE_ADAPTERS", "")       # "name=/mnt/halo/checkpoints/<run>/checkpoint-N,..."

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    # Modal's runner needs `python` and its client's dependencies. They go to a side directory on the runner's path only,
    # so vLLM keeps the image's own packages.
    .dockerfile_commands(["RUN ln -sf \"$(command -v python3)\" /usr/local/bin/python",
                          "RUN python3 -m pip install --no-cache-dir --target /opt/modal_rt modal==1.7.0"])
    .env({"HF_HOME": "/mnt/halo/hf", "SERVE_ADAPTERS": ADAPTERS,
          "PYTHONPATH": f"{VLLM_PYTHONPATH}:/opt/modal_rt"})
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
app = modal.App("halo-grounded-serve")
secret = modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", ""),
                                 "VLLM_API_KEY": os.environ.get("VLLM_API_KEY", "")})


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, secrets=[secret], timeout=4 * 3600,
              scaledown_window=600, max_containers=1)
@modal.concurrent(max_inputs=64)
@modal.web_server(port=8000, startup_timeout=1800)
def serve():
    cmd = ["vllm", "serve", MODEL, "--port", "8000", "--host", "0.0.0.0", "--max-model-len", "8192",
           "--gpu-memory-utilization", "0.92", "--enable-auto-tool-choice", "--tool-call-parser", "gemma4",
           "--reasoning-parser", "gemma4", "--moe-backend", "triton",
           "--api-key", os.environ["VLLM_API_KEY"]]
    adapters = [a for a in os.environ.get("SERVE_ADAPTERS", "").split(",") if a]
    if adapters:
        # vLLM reserves GPU slots for MoE expert LoRA too, so only two adapters stay resident; the rest swap from CPU.
        cmd += ["--enable-lora", "--max-lora-rank", "64", "--max-loras", str(min(2, len(adapters))),
                "--max-cpu-loras", str(max(2, len(adapters))), "--lora-modules", *adapters]
    subprocess.Popen(cmd, env={**os.environ, "PYTHONPATH": VLLM_PYTHONPATH})
