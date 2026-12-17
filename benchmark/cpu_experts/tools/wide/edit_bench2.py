"""Edit bench v2: the 3 original edit tasks plus 15 synthetic stdlib edits (3 per kind), one greedy request each.
Saves each response's text so a run can be replayed offline. usage: edit_bench2.py PORT OUT.json"""
import json, sys, time, urllib.request, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from tasks import bench3, wide_set
port, out = sys.argv[1], sys.argv[2]
key = (pathlib.Path.home() / ".config/qwen4/api-key").read_text().strip()


def subset():
    picked, files, per = [], set(), {}
    for name, code, ask, _ in wide_set():
        f, kind = name.split(':')
        if f in ('fnmatch.py', 'shlex.py', 'textwrap.py') or f in files or per.get(kind, 0) >= 3:
            continue
        picked.append((name, code, ask)); files.add(f); per[kind] = per.get(kind, 0) + 1
    return [(n, c, a) for n, c, a, _ in bench3()] + picked


res = []
for name, code, ask in subset():
    body = {"model": "qwen4", "temperature": 0, "max_tokens": 3000,
            "messages": [{"role": "user", "content": f"Here is a file:\n```python\n{code}```\n\n{ask}"}],
            "chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "off"}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    t0 = time.perf_counter(); j = json.load(urllib.request.urlopen(req, timeout=900)); dt = time.perf_counter() - t0
    u = j.get("usage", {}); txt = j["choices"][0]["message"].get("content") or ""
    res.append({"task": name, "wall_s": round(dt, 2), "completion_tokens": u.get("completion_tokens"),
                "prompt_tokens": u.get("prompt_tokens"), "chars": len(txt), "text": txt})
    print(json.dumps({k: v for k, v in res[-1].items() if k != "text"}), flush=True)
json.dump(res, open(out, "w"))
