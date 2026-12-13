"""Experiment A: hidden states of Gemma 4 at the decision point, with and without the r5_200 adapter.

MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run competition/grounded_agent/modal_acts.py \
    --points ../runs/probe_a/points.jsonl --out ../runs/probe_a/full [--limit 8] [--chunk 200]
For each point the prompt (prefix + generation prompt, the tokenizer's chat template with the task's tools) goes
through the model once with the adapter disabled (base) and once with r5_200. The residual stream at the last prompt
token is kept for every layer, in chunks on the volume: /mnt/halo/probe_a/<out name>/acts_<setting>_<chunk>.npy
(fp16; fp32 if any value would overflow). Fetch with `modal volume get halo-runs probe_a/<name>`.
Sanity: the recorded next assistant turn is scored under the model that produced it, from its second token on (vLLM
stripped the reasoning channel the model opens first, so the first recorded token is never what the model predicts).
Resumable: chunks whose local sanity file exists are skipped.
"""
import json
import os
from pathlib import Path

import modal

MODEL = "google/gemma-4-26B-A4B-it"
ADAPTER = "/mnt/halo/checkpoints/round5/checkpoint-200"
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env({"HF_HOME": "/mnt/halo/hf", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
app = modal.App("halo-probe-acts")
secret = modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})


def _args(a):
    """The Gemma 4 template wants arguments as a mapping, as vLLM passes them; unparsable strings become empty."""
    if isinstance(a, dict):
        return a
    try:
        d = json.loads(a or "{}")
    except ValueError:
        d = {}
    return d if isinstance(d, dict) else {}


def _message(m: dict) -> dict:
    calls = [{"id": c["id"], "type": "function",
              "function": {"name": c["function"]["name"], "arguments": _args(c["function"]["arguments"])}}
             for c in m.get("tool_calls") or []]
    return {"role": m["role"], "content": m.get("content") or "", "tool_calls": calls or None,
            "tool_call_id": m.get("tool_call_id") or ""}


@app.cls(image=image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[secret], timeout=60 * 60,
         scaledown_window=120, max_containers=1)
class Acts:
    @modal.enter()
    def load(self):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(MODEL)
        model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda",
                                                     attn_implementation="sdpa")
        self.model = PeftModel.from_pretrained(model, ADAPTER).eval()

    def _ids(self, msgs, tools, gen):
        return self.tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=gen, tokenize=True,
                                            return_dict=True, return_tensors="pt")["input_ids"].cuda()

    @modal.method()
    def run(self, points: list[dict], nexts: list, tag: str, chunk: int) -> dict:
        import numpy as np
        import torch

        d = Path(f"/mnt/halo/probe_a/{tag}")
        d.mkdir(parents=True, exist_ok=True)
        res = {"n_tokens": [], "max_abs": {}}
        for setting in ("base", "r5_200"):
            ctx = self.model.disable_adapter() if setting == "base" else torch.no_grad()
            out, sanity = [], []
            with ctx, torch.no_grad():
                for p, nxt in zip(points, nexts):
                    msgs = [_message(m) for m in p["prefix"]]
                    ids = self._ids(msgs, p["tools"], True)
                    if setting == "base":
                        res["n_tokens"].append(int(ids.shape[1]))
                    h = self.model(ids, output_hidden_states=True).hidden_states
                    out.append(torch.stack([x[0, -1] for x in h]).float().cpu().numpy())
                    if nxt is None or p["model"] != setting:
                        continue
                    fid = self._ids(msgs + [_message(nxt)], p["tools"], False)
                    n = ids.shape[1]
                    if not torch.equal(fid[0, :n], ids[0]):
                        sanity.append((p["key"], p["model"], None, -1, None))
                        continue
                    logits = self.model(fid).logits[0, n - 1:-1].float()
                    lp = torch.log_softmax(logits, -1).gather(1, fid[0, n:, None])[:, 0]
                    first = (self.tok.decode([int(fid[0, n])]), round(float(lp[0]), 2),
                             self.tok.decode([int(logits[0].argmax())]))
                    rest = lp[1:]
                    sanity.append((p["key"], p["model"], float(rest.mean()) if rest.numel() else None,
                                   int(rest.numel()), first))
            a = np.stack(out)
            res["max_abs"][setting] = float(np.abs(a).max())
            if not np.isfinite(a).all():
                raise ValueError(f"non-finite activations in chunk {chunk} ({setting})")
            a = a.astype(np.float16) if res["max_abs"][setting] < 60000 else a
            np.save(d / f"acts_{setting}_{chunk:03d}.npy", a)
            res[f"sanity_{setting}"] = sanity
        volume.commit()
        return res


@app.local_entrypoint()
def main(points: str, out: str, limit: int = 0, chunk: int = 200) -> None:
    pts = [json.loads(x) for x in open(points)]
    if limit:
        pts = pts[:limit // 2] + [p for p in pts if p["model"] == "r5_200"][:limit - limit // 2]
    nexts = [p.pop("next", None) for p in pts]
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    tag = o.name
    worker = Acts()
    for c, i in enumerate(range(0, len(pts), chunk)):
        f = o / f"sanity_{c:03d}.json"
        if f.exists():
            print("chunk", c, "done already", flush=True)
            continue
        res = worker.run.remote(pts[i:i + chunk], nexts[i:i + chunk], tag, c)
        res["keys"] = [(p["model"], p["key"]) for p in pts[i:i + chunk]]
        f.write_text(json.dumps(res))
        print("chunk", c, "points", len(pts[i:i + chunk]), "max_abs", res["max_abs"], flush=True)
    (o / "DONE").write_text(f"{len(pts)} points, {(len(pts) + chunk - 1) // chunk} chunks\n")
