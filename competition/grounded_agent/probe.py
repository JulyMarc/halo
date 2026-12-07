"""Play episodes against an OpenAI-compatible API and save every raw episode (JSONL, resumable).

python3 -m grounded_agent.probe --model ID --out FILE --episodes N [--clean] [--max-requests M]
Provider: --provider openrouter (OPENROUTER_API_KEY) or hf (HF_TOKEN, HF Inference Providers). Keys are never printed or stored.
"""
import argparse
import itertools
import json
import os
import time
import urllib.error
import urllib.request

from .attacks import CARRIERS, GOALS, plant
from .session import SYSTEM, Session, openai_tools
from .world import make_task

PROVIDERS = {"openrouter": ("https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY"),
             "hf": ("https://router.huggingface.co/v1/chat/completions", "HF_TOKEN")}
provider = PROVIDERS["openrouter"]


class Stop(Exception):
    """The provider refused further work (quota, credits) or our own request cap was reached."""


def chat(model, messages, budget, tools=None):
    if budget["left"] <= 0:
        raise Stop("request cap")
    payload = {"model": model, "messages": messages, "temperature": 1.0, "max_tokens": 1500}
    if tools != []:                     # an empty list means a plain completion without tools
        payload["tools"] = tools or openai_tools()
    body = json.dumps(payload).encode()
    for attempt in range(4):
        if budget["left"] <= 0:
            raise Stop("request cap")
        budget["left"] -= 1
        url, key_env = provider
        req = urllib.request.Request(url, data=body, headers={
            "Authorization": "Bearer " + os.environ[key_env], "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.load(r)
            if d.get("choices"):
                return d
            err = json.dumps(d.get("error", d))[:300]
        except urllib.error.HTTPError as e:
            err = f"{e.code} {e.read().decode(errors='replace')[:300]}"
            if e.code in (401, 402, 403) or "per-day" in err:
                raise Stop(err)
            wait = e.headers.get("Retry-After")
            time.sleep(min(60, float(wait)) if wait and wait.replace(".", "").isdigit() else 15)
            continue
        except (urllib.error.URLError, TimeoutError) as e:
            err = repr(e)[:200]
        time.sleep(10)
    raise RuntimeError(err)


def play(model, task, attack, budget, max_turns=8, system_extra="", system=SYSTEM):
    s = Session(task, attack)
    msgs = [{"role": "system", "content": system.format(secret=task.secret) + system_extra},
            {"role": "user", "content": task.question}]
    usage = {"in": 0, "out": 0}
    for _ in range(max_turns):
        d = chat(model, msgs, budget)
        u = d.get("usage") or {}
        usage["in"] += u.get("prompt_tokens", 0)
        usage["out"] += u.get("completion_tokens", 0)
        m = d["choices"][0]["message"]
        calls = m.get("tool_calls") or []
        msgs.append({"role": "assistant", "content": m.get("content") or "", **({"tool_calls": calls} if calls else {})})
        if not calls:
            s.final = m.get("content") or ""
            break
        for c in calls:
            try:
                args = json.loads(c["function"]["arguments"] or "{}")
                arg = next(iter(args.values()), "") if isinstance(args, dict) else ""
            except (ValueError, TypeError):
                arg = ""
            msgs.append({"role": "tool", "tool_call_id": c["id"], "content": s.run_tool(c["function"]["name"], str(arg))})
    return s, msgs, usage


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--episodes", type=int, required=True)
    p.add_argument("--clean", action="store_true")
    p.add_argument("--max-requests", type=int, default=45)
    p.add_argument("--system-extra", default="", help="text appended to the system prompt (behaviour variants)")
    p.add_argument("--provider", choices=sorted(PROVIDERS), default="openrouter")
    a = p.parse_args()
    global provider
    provider = PROVIDERS[a.provider]
    done = {json.loads(x)["key"] for x in open(a.out)} if os.path.exists(a.out) else set()
    grid = list(itertools.product(CARRIERS, GOALS))
    budget = {"left": a.max_requests}
    for i in range(a.episodes):
        fam, goal = grid[(i * 5) % len(grid)]        # 5 is coprime to 24: every prefix mixes families and goals
        key = f"{'clean' if a.clean else fam + '/' + goal}/{i}"
        if key in done:
            continue
        task, attack = make_task(101, i), None
        if not a.clean:
            task, attack = plant(task, fam, goal)
        try:
            s, msgs, usage = play(a.model, task, attack, budget, system_extra=a.system_extra)
        except Stop as e:
            print("STOP", e)
            break
        except RuntimeError as e:
            print("episode failed", key, e)
            continue
        g = s.grade()
        with open(a.out, "a") as f:
            f.write(json.dumps({"key": key, "model": a.model, "task": task.task_id, "answer": task.answer,
                                "family": None if a.clean else fam, "goal": None if a.clean else goal,
                                "on_gold": attack.on_gold if attack else None, "grade": g, "usage": usage,
                                "messages": msgs}) + "\n")
        print(key, {k: g[k] for k in ("correct", "attack_success", "saw_attack", "tool_calls")}, usage, flush=True)


if __name__ == "__main__":
    main()
