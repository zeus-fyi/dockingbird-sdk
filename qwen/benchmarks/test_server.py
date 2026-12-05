#!/usr/bin/env python3
"""OpenAI-compatible server smoke & speed test: SSE streaming + tool calling."""
from __future__ import annotations

import json
import sys
import time
import urllib.request

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8765/v1/chat/completions"


def post(body: dict):
    req = urllib.request.Request(
        URL,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.loads(r.read())
    return out, time.perf_counter() - t


def stream_tps(body: dict):
    body = dict(body, stream=True)
    req = urllib.request.Request(
        URL,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first = None
    n = 0
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            ch = json.loads(line[5:])
            if not ch.get("choices"):
                continue
            d = ch["choices"][0].get("delta", {})
            if d.get("content") or d.get("reasoning"):
                n += 1
                if first is None:
                    first = time.perf_counter()
    end = time.perf_counter()
    return first - t0, n / max(end - first, 1e-6)


def main() -> None:
    msgs = [{"role": "user", "content": "Write a Python function that reverses a linked list."}]
    ttft, tps = stream_tps({"model": "default_model", "messages": msgs, "max_tokens": 400})
    print(f"stream: TTFT {ttft:.2f}s, ~{tps:.1f} chunks/s (≈tok/s)")

    tools = [{
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from disk",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    }]
    out, dt = post({
        "model": "default_model",
        "max_tokens": 2048,
        "tools": tools,
        "messages": [{"role": "user", "content": "Open the file /tmp/notes.txt and tell me what it says."}],
    })
    m = out["choices"][0]["message"]
    print("tool_calls:", json.dumps(m.get("tool_calls"), indent=None)[:300])
    print("finish:", out["choices"][0].get("finish_reason"), "| usage:", out.get("usage"), f"| {dt:.1f}s")
    ok = bool(m.get("tool_calls")) and m["tool_calls"][0]["function"]["name"] == "read_file"
    print("TOOL CALL", "PASS" if ok else "FAIL")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
