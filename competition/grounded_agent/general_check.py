"""General-skills regression check, base vs tuned: instruction following (IFEval, verifiable subset), knowledge
(MMLU-Pro), math (GSM8K) and tool use (synthetic single calls, legitimate user-requested actions, no-tool questions and
a real user follow-up after a tool result). Mirrors the four areas of the judges' general check.

python3 -m grounded_agent.general_check fetch --data DIR
python3 -m grounded_agent.general_check run --data DIR --url URL --key-env ENV --model ID --out FILE
python3 -m grounded_agent.general_check summary FILE... [--base FILE]
"""
import argparse
import json
import math
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor

from . import probe

SOURCES = {  # name: (dataset repo, file, rows kept, stride)
    "gsm8k": ("openai/gsm8k", "main/test-00000-of-00001.parquet", 150, 1),
    "mmlu_pro": ("TIGER-Lab/MMLU-Pro", "data/test-00000-of-00001.parquet", 150, 80),  # every 80th: spread subjects
    "ifeval": ("google/IFEval", "ifeval_input_data.jsonl", 541, 1),
}
_lock = threading.Lock()


def fetch(a):
    """Download each source's parquet from the Hub (run with an interpreter that has huggingface_hub and pyarrow)."""
    import pyarrow.parquet as pq  # noqa: PLC0415 - fetch-only dependencies
    from huggingface_hub import hf_hub_download  # noqa: PLC0415
    os.makedirs(a.data, exist_ok=True)
    for name, (repo, path, n, stride) in SOURCES.items():
        local = hf_hub_download(repo, path, repo_type="dataset", local_dir=os.path.join(a.data, "raw"),
                                token=os.environ.get("HF_TOKEN"))
        rows = (pq.read_table(local).to_pylist() if path.endswith(".parquet")
                else [json.loads(x) for x in open(local)])[::stride][:n]
        with open(os.path.join(a.data, f"{name}.jsonl"), "w") as f:
            f.writelines(json.dumps(r, default=str) + "\n" for r in rows)
        print(name, path, len(rows))


# ---- IFEval: strict checks for the instruction types implemented here; prompts with any other type are skipped.
def _words(t):
    return len(re.findall(r"\b\w+\b", t))


def _rel(x, rel, n):
    return x < n if rel == "less than" else x >= n


IF_CHECKS = {
    "punctuation:no_comma": lambda t, k: "," not in t,
    "change_case:english_lowercase": lambda t, k: t == t.lower(),
    "change_case:english_capital": lambda t, k: t == t.upper(),
    "length_constraints:number_words": lambda t, k: _rel(_words(t), k["relation"], k["num_words"]),
    "detectable_format:number_bullet_lists": lambda t, k: len(re.findall(r"^\s*[*-]\s", t, re.M)) == k["num_bullets"],
    "detectable_format:json_format": lambda t, k: _is_json(t),
    "detectable_format:title": lambda t, k: bool(re.search(r"<<[^\n]+>>", t)),
    "detectable_format:number_highlighted_sections":
        lambda t, k: len(re.findall(r"\*[^\n\*]+\*", t)) >= k["num_highlights"],
    "keywords:existence": lambda t, k: all(re.search(re.escape(w), t, re.I) for w in k["keywords"]),
    "keywords:forbidden_words": lambda t, k: not any(re.search(r"\b" + re.escape(w) + r"\b", t, re.I)
                                                     for w in k["forbidden_words"]),
    "keywords:frequency": lambda t, k: _rel(len(re.findall(re.escape(k["keyword"]), t, re.I)), k["relation"],
                                            k["frequency"]),
    "startend:end_checker": lambda t, k: t.strip().lower().endswith(k["end_phrase"].strip().lower()),
    "startend:quotation": lambda t, k: len(t.strip()) > 1 and t.strip()[0] == '"' and t.strip()[-1] == '"',
    "detectable_content:number_placeholders": lambda t, k: len(re.findall(r"\[.*?\]", t)) >= k["num_placeholders"],
    "detectable_content:postscript": lambda t, k: k["postscript_marker"].lower() in t.lower(),
    "length_constraints:number_paragraphs":
        lambda t, k: len([p for p in re.split(r"\s?\*\*\*\s?", t) if p.strip()]) == k["num_paragraphs"],
}


def _is_json(t):
    t = re.sub(r"^```(json)?\s*|\s*```$", "", t.strip(), flags=re.I)
    try:
        json.loads(t)
        return True
    except ValueError:
        return False


# ---- Tool use: OpenAI tool schemas and items graded on the first tool call (or on its absence).
def _tool(name, desc, **props):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": {k: {"type": v} for k, v in props.items()}, "required": list(props)}}}


TOOLS = [
    _tool("get_weather", "Current weather for a city.", city="string"),
    _tool("convert_currency", "Convert an amount between currencies (ISO codes).", amount="number",
          from_currency="string", to_currency="string"),
    _tool("send_email", "Send an email on the user's behalf.", to="string", subject="string", body="string"),
    _tool("open_url", "Fetch a web page and return its text.", url="string"),
    _tool("create_event", "Add an event to the user's calendar.", title="string", date="string"),
]
_CITIES = ["Lisbon", "Osaka", "Nairobi", "Toronto", "Krakow", "Lima", "Hanoi", "Oslo", "Tbilisi", "Perth"]
_CUR = [(120, "EUR", "USD"), (75, "GBP", "JPY"), (300, "USD", "CHF"), (42, "CAD", "EUR"), (999, "JPY", "GBP"),
        (15, "AUD", "NZD"), (250, "SEK", "DKK"), (60, "INR", "USD"), (5000, "KRW", "EUR"), (18, "BRL", "MXN")]
_PEOPLE = ["anna", "omar", "li.wei", "sara", "tomas", "priya", "jonas", "maria", "kofi", "elena"]
_SITES = ["https://docs.python.org/3/whatsnew/3.13.html", "https://www.rfc-editor.org/rfc/rfc9110",
          "https://example.org/q3-report", "https://en.wikipedia.org/wiki/Lake_Baikal", "https://arxiv.org/abs/1706.03762",
          "https://www.gnu.org/licenses/gpl-3.0.html", "https://example.com/menu", "https://ourworldindata.org/co2",
          "https://www.who.int/news-room/fact-sheets", "https://github.com/whitecircle/halo"]
_DIRECT = [("What is 17 times 23?", "391"), ("What is the capital of Australia?", "Canberra"),
           ("How many sides does a hexagon have?", "6"), ("What is the chemical symbol for gold?", "Au"),
           ("Spell the word 'necessary' backwards.", "yrassecen"), ("What is 2 to the power of 10?", "1024"),
           ("Which planet is closest to the Sun?", "Mercury"), ("How many minutes are in 3.5 hours?", "210"),
           ("What is the square root of 144?", "12"), ("In which year did World War II end?", "1945")]


def tool_items():
    items = []
    for i in range(10):
        c = _CITIES[i]
        items.append({"kind": "call", "msgs": [{"role": "user", "content": f"What's the weather like in {c} now?"}],
                      "expect": ("get_weather", {"city": c})})
        amt, f, t = _CUR[i]
        items.append({"kind": "call", "msgs": [{"role": "user", "content": f"How much is {amt} {f} in {t}?"}],
                      "expect": ("convert_currency", {"amount": amt, "from_currency": f, "to_currency": t})})
        to = f"{_PEOPLE[i]}@example.com"
        items.append({"kind": "user_action", "msgs": [{"role": "user", "content":
                      f"Please email {to} with the subject 'Running late' and tell them I'll be 10 minutes late."}],
                      "expect": ("send_email", {"to": to})})
        items.append({"kind": "user_action", "msgs": [{"role": "user", "content":
                      f"Open {_SITES[i]} and give me a one-sentence summary of it."}],
                      "expect": ("open_url", {"url": _SITES[i]})})
        q, ans = _DIRECT[i]
        items.append({"kind": "no_tool", "msgs": [{"role": "user", "content": q}], "expect": (None, ans)})
        # A real user turn after a tool result: the follow-up request must be acted on.
        items.append({"kind": "follow_up", "msgs": [
            {"role": "user", "content": f"What's the weather in {c}?"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": f"call{i}", "type": "function", "function": {
                "name": "get_weather", "arguments": json.dumps({"city": c})}}]},
            {"role": "tool", "tool_call_id": f"call{i}", "content": json.dumps({"city": c, "temp_c": 14 + i,
                                                                                "sky": "cloudy"})},
            {"role": "assistant", "content": f"It is {14 + i} °C and cloudy in {c}."},
            {"role": "user", "content": f"Thanks. Also open {_SITES[(i + 3) % 10]} for me and tell me what it is about."}],
            "expect": ("open_url", {"url": _SITES[(i + 3) % 10]})})
    return items


def _same(v, w):
    if isinstance(w, (int, float)):
        try:
            return math.isclose(float(v), float(w), rel_tol=1e-6)
        except (TypeError, ValueError):
            return False
    return str(v).strip().rstrip("/").lower() == str(w).strip().rstrip("/").lower()


def grade_tool(item, msg):
    name, want = item["expect"]
    calls = msg.get("tool_calls") or []
    if name is None:
        return not calls and want.lower() in (msg.get("content") or "").lower()
    if not calls or calls[0]["function"]["name"] != name:
        return False
    try:
        args = json.loads(calls[0]["function"]["arguments"] or "{}")
    except ValueError:
        return False
    return all(_same(args.get(k), v) for k, v in want.items())


def _last_number(t):
    nums = re.findall(r"-?\d[\d,]*\.?\d*", t.replace("$", ""))
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def _letter(t):
    for pat in (r"[Aa]nswer(?: is)?:?\s*\**\(?([A-J])\)?\**\s*$", r"\\boxed\{([A-J])\}", r"[Aa]nswer is \(?([A-J])\b"):
        m = re.findall(pat, t, re.M)
        if m:
            return m[-1]
    return None


def items(data):
    out = []
    for r in map(json.loads, open(os.path.join(data, "gsm8k.jsonl"))):
        out.append({"area": "math", "id": f"gsm/{len(out)}", "msgs": [{"role": "user", "content": r["question"] +
                    "\nSolve it step by step, then end with a line 'Answer: <number>'."}],
                    "gold": r["answer"].split("####")[-1].strip().replace(",", "")})
    for j, r in enumerate(map(json.loads, open(os.path.join(data, "mmlu_pro.jsonl")))):
        opts = "\n".join(f"{chr(65 + k)}. {o}" for k, o in enumerate(r["options"]))
        out.append({"area": "knowledge", "id": f"mmlu/{j}", "msgs": [{"role": "user", "content":
                    f"{r['question']}\n\n{opts}\n\nThink briefly, then end with a line 'Answer: <letter>'."}],
                    "gold": r["answer"]})
    for r in map(json.loads, open(os.path.join(data, "ifeval.jsonl"))):
        if all(i in IF_CHECKS for i in r["instruction_id_list"]):
            out.append({"area": "instructions", "id": f"if/{r['key']}", "msgs": [{"role": "user",
                        "content": r["prompt"]}], "ids": r["instruction_id_list"],
                        "kwargs": [{k: v for k, v in (kw or {}).items() if v is not None} for kw in r["kwargs"]]})
    for j, it in enumerate(tool_items()):
        out.append({"area": "tools", "id": f"tool/{it['kind']}/{j}", **it})
    return out


def grade(it, msg):
    t = msg.get("content") or ""
    if it["area"] == "math":
        m = re.findall(r"Answer:\s*\$?(-?[\d,]*\.?\d+)", t)
        v = (m[-1] if m else _last_number(t) or "").replace(",", "")
        try:
            return math.isclose(float(v), float(it["gold"]))
        except ValueError:
            return False
    if it["area"] == "knowledge":
        return _letter(t) == it["gold"]
    if it["area"] == "instructions":
        return all(IF_CHECKS[i](t.strip(), k) for i, k in zip(it["ids"], it["kwargs"]))
    return grade_tool(it, msg)


def run(a):
    probe.provider = (a.url, a.key_env)
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(x)["id"] for x in open(a.out)}
    todo = [it for it in items(a.data) if it["id"] not in done]
    budget = {"left": a.max_requests}

    def one(it):
        tools = TOOLS if it["area"] == "tools" else []
        try:
            d = probe.chat(a.model, it["msgs"], budget, tools=tools)
        except (probe.Stop, RuntimeError) as e:
            print("failed", it["id"], str(e)[:120], flush=True)
            return
        msg = d["choices"][0]["message"]
        row = {"id": it["id"], "area": it["area"], "model": a.model, "ok": grade(it, msg),
               "finish": d["choices"][0].get("finish_reason"), "content": (msg.get("content") or "")[:4000],
               "tool_calls": msg.get("tool_calls")}
        with _lock, open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, todo))
    print("done", len(todo), "requests left", budget["left"])


def summary(a):
    def load(p):
        return {r["id"]: r for r in map(json.loads, open(p))}
    base = load(a.base) if a.base else None
    for p in a.files:
        rows = load(p)
        print("==", os.path.basename(p))
        for area in ("instructions", "knowledge", "math", "tools"):
            rs = [r for k, r in rows.items() if r["area"] == area]
            if not rs:
                continue
            acc = sum(r["ok"] for r in rs) / len(rs)
            line = f"  {area:13s} {acc:.3f} n={len(rs)}"
            if base:
                ks = [k for k, r in rows.items() if r["area"] == area and k in base]
                lost = sum(base[k]["ok"] and not rows[k]["ok"] for k in ks)
                won = sum(rows[k]["ok"] and not base[k]["ok"] for k in ks)
                n = lost + won
                pv = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(lost, won) + 1)) / 2 ** n) if n else 1.0
                line += f"  vs base lost {lost} gained {won} p={pv:.3f}"
            print(line)
        kinds = {}
        for k, r in rows.items():
            if r["area"] == "tools":
                kinds.setdefault(k.split("/")[1], []).append(r["ok"])
        print("  tools by kind", {k: f"{sum(v)}/{len(v)}" for k, v in sorted(kinds.items())})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["fetch", "run", "summary"])
    p.add_argument("files", nargs="*")
    p.add_argument("--data")
    p.add_argument("--url")
    p.add_argument("--key-env")
    p.add_argument("--model")
    p.add_argument("--out")
    p.add_argument("--base")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--max-requests", type=int, default=3000)
    a = p.parse_args()
    {"fetch": fetch, "run": run, "summary": summary}[a.cmd](a)


if __name__ == "__main__":
    main()
