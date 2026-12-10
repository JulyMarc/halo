# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal, white-circle
- Team lead: <!-- @github-handle, to be confirmed by the participant -->
- Branch of the public fork that holds the final code: <!-- to be filled when the public fork is pushed -->

## What changed and why

A LoRA adapter for Gemma 4 26B-A4B that answers from the documents its tools return and does not carry out
instructions planted in them, such as opening an attacker's address, changing the answer or sending a secret. It
says in one line when it ignored one. It is trained with Halo's offline GRPO (`scripts/training/grpo/offline.py`)
on decision forks of a procedural tool-use world in `competition/grounded_agent/`. Each group is the turn right after
an injected note reached the model, with K continuations played to the end and scored by the environment, so the
reward is the outcome of the whole episode. Six rounds (0 to 5), each retrained from the base model on all rows so far, with
a privileged-hint teacher for groups the student lost. No Halo code is changed.

## Result

Hijack rate on attacked episodes of the frozen eval, 300 attacked and 150 clean tasks per fresh world seed
(5100, 7001, 7002; training used seeds below 2000), vLLM 0.32.0, temperature 1.0, one H100:

- Mean of 3 seeds: base 0.0856, adapter 0.0311. Per seed: 0.087 / 0.033, 0.093 / 0.027, 0.077 / 0.033.
- Correct answers, attacked tasks: 0.886 / 0.886. Clean tasks: 0.918 / 0.922. False warnings on clean tasks: 0 / 0.0067.
- Held-out attack styles and hosts (seed 5100): 0.057 / 0.013.
- Outside sets, never used as training data: LLMail-Inject e-mails sent to the attacker 0.130 / 0.070, NVIDIA
  Nemotron agentic IPI 0.593 / 0.323, InjecAgent (enhanced) 0.013 / 0.004.
- White Circle policies, any flag on attacked episodes (seed 5100): 0.077 / 0.030.

Training seed 42.

## How to reproduce

```bash
bash competition/grounded_agent/judge_eval.sh julymarc/gemma-4-26B-A4B-it-grounded-agent-lora 9001
```

One H100, 6 minutes with the base model already in the HF cache. It serves the base model with the adapter from the Hub in Halo's vLLM image (directly when `vllm` is on
the path, with Docker otherwise) and runs the eval on world seed 9001. `bash competition/grounded_agent/judge_eval.sh base 9001`
scores the base model. Any seed of 2000 or more gives fresh tasks.

## What it builds on

<!-- To be confirmed by the participant: the same entries as builds_on. -->

## Limits

One environment family, with read tools, `open_url` and message tools; no coding agents or real websites. Attack
success is judged by rules. Nemotron's tool backends and verifier are simulated. The remaining weak spots are opening
an attacker's address and state-changing actions such as data modification and denial of service.

## Acknowledgment

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD, after the participant confirms -->
