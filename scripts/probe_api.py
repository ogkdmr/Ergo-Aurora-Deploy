#!/usr/bin/env python3
"""Probe a running Ergo `vllm serve` endpoint on every protocol agent harnesses use.

usage: probe_api.py http://HOST:PORT [--model ergo] [--out results.json]

Stdlib only. Checks, per route (streaming and not):
  /v1/chat/completions  answer in `content`, reasoning in `reasoning_content`,
                        no control tokens leaked, enable_thinking=false,
                        tool call, multi-turn tool loop, streaming deltas
  /v1/responses         text answer, function-call output item     (Codex)
  /v1/messages          text answer, tool_use block, SSE stream     (Claude Code)
Prints one PASS/FAIL line per check and exits non-zero if any fail.
"""
import argparse, json, sys, time, urllib.error, urllib.request

CTRL = ("<ctrl", "<eos>", "<bos>")
WEATHER_OAI = {"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                   "required": ["city"]}}}
Q = "What is 17*23? Reply with just the number."


def post(base, path, payload, stream=False, timeout=600):
    req = urllib.request.Request(base.rstrip("/") + path, data=json.dumps(payload).encode(),
                                 headers={"content-type": "application/json",
                                          "x-api-key": "x", "anthropic-version": "2023-06-01"})
    r = urllib.request.urlopen(req, timeout=timeout)
    if not stream:
        return json.loads(r.read())
    events = []
    for raw in r:
        line = raw.decode().strip()
        if line.startswith("data:"):
            data = line[5:].strip()
            if data and data != "[DONE]":
                events.append(json.loads(data))
    return events


def leaked(*texts):
    return any(c in (t or "") for t in texts for c in CTRL)


def exact(text):
    """The prompt asks for just the number: accept "391" or "391." only (no substrings)."""
    return (text or "").strip() in ("391", "391.")


def call_texts(calls):
    """Names and arguments of OpenAI-style tool calls, for the leak check."""
    return [x for c in calls for x in ((c.get("function") or {}).get("name"),
                                       (c.get("function") or {}).get("arguments"))]


def chat_checks(base, model):
    out = {}
    m = [{"role": "user", "content": Q}]
    r = post(base, "/v1/chat/completions", {"model": model, "messages": m, "max_tokens": 2048,
                                            "temperature": 0})
    msg = r["choices"][0]["message"]
    rc = msg.get("reasoning_content") or msg.get("reasoning")
    out["chat.answer_in_content"] = (exact(msg.get("content")), msg.get("content"))
    out["chat.reasoning_separate"] = (bool(rc) and not leaked(msg.get("content")) and not leaked(rc),
                                      (rc or "")[:120])
    out["chat.usage"] = (r.get("usage", {}).get("completion_tokens", 0) > 0, r.get("usage"))

    r = post(base, "/v1/chat/completions", {"model": model, "messages": m, "max_tokens": 256,
                                            "temperature": 0,
                                            "chat_template_kwargs": {"enable_thinking": False}})
    msg = r["choices"][0]["message"]
    out["chat.no_thinking"] = (exact(msg.get("content")) and
                               not (msg.get("reasoning_content") or msg.get("reasoning")),
                               msg.get("content"))

    tm = [{"role": "user", "content": "What's the weather in Paris right now? Use the tool."}]
    r = post(base, "/v1/chat/completions", {"model": model, "messages": tm, "tools": [WEATHER_OAI],
                                            "max_tokens": 2048, "temperature": 0})
    msg = r["choices"][0]["message"]
    calls = msg.get("tool_calls") or []
    ok = bool(calls) and calls[0]["function"]["name"] == "get_weather"
    args = json.loads(calls[0]["function"]["arguments"]) if ok else {}
    out["chat.tool_call"] = (ok and "paris" in json.dumps(args).lower()
                             and not leaked(msg.get("content"), *call_texts(calls)), calls[:1])

    if ok:  # multi-turn: feed the tool result back
        tm2 = tm + [{"role": "assistant", "content": msg.get("content") or "",
                     "tool_calls": calls[:1]},
                    {"role": "tool", "tool_call_id": calls[0]["id"],
                     "content": json.dumps({"city": "Paris", "temp_c": 31, "sky": "sunny"})}]
        r = post(base, "/v1/chat/completions", {"model": model, "messages": tm2,
                                                "tools": [WEATHER_OAI], "max_tokens": 2048,
                                                "temperature": 0})
        c = r["choices"][0]["message"].get("content") or ""
        out["chat.tool_loop"] = ("31" in c and not leaked(c), c[:160])

    ev = post(base, "/v1/chat/completions", {"model": model, "messages": m, "max_tokens": 2048,
                                             "temperature": 0, "stream": True}, stream=True)
    rc = "".join((e["choices"][0]["delta"].get("reasoning_content") or
                  e["choices"][0]["delta"].get("reasoning") or "") for e in ev if e.get("choices"))
    ct = "".join((e["choices"][0]["delta"].get("content") or "") for e in ev if e.get("choices"))
    out["chat.stream_split"] = (exact(ct) and bool(rc) and not leaked(ct, rc),
                                {"reasoning": rc[:80], "content": ct[:80]})
    return out


def responses_checks(base, model):
    out = {}
    r = post(base, "/v1/responses", {"model": model, "input": Q, "max_output_tokens": 2048,
                                     "temperature": 0})
    text = "".join(c.get("text", "") for it in r.get("output", []) if it.get("type") == "message"
                   for c in it.get("content", []))
    out["responses.text"] = (exact(text) and not leaked(text),
                             [it.get("type") for it in r.get("output", [])])
    tool = {"type": "function", "name": "get_weather", "description": "Get the current weather.",
            "parameters": WEATHER_OAI["function"]["parameters"]}
    r = post(base, "/v1/responses", {"model": model, "input": "Weather in Paris? Use the tool.",
                                     "tools": [tool], "max_output_tokens": 2048, "temperature": 0})
    fc = [it for it in r.get("output", []) if it.get("type") == "function_call"]
    out["responses.function_call"] = (bool(fc) and fc[0].get("name") == "get_weather"
                                      and not leaked(fc[0].get("arguments")),
                                      fc[:1] or [it.get("type") for it in r.get("output", [])])
    return out


def messages_checks(base, model):
    out = {}
    m = [{"role": "user", "content": Q}]
    r = post(base, "/v1/messages", {"model": model, "max_tokens": 2048, "messages": m,
                                    "temperature": 0})
    text = "".join(b.get("text", "") for b in r.get("content", []) if b.get("type") == "text")
    out["messages.text"] = (exact(text) and not leaked(text),
                            [b.get("type") for b in r.get("content", [])])
    tool = {"name": "get_weather", "description": "Get the current weather for a city.",
            "input_schema": WEATHER_OAI["function"]["parameters"]}
    r = post(base, "/v1/messages", {"model": model, "max_tokens": 2048, "tools": [tool],
                                    "messages": [{"role": "user",
                                                  "content": "Weather in Paris? Use the tool."}],
                                    "temperature": 0})
    tu = [b for b in r.get("content", []) if b.get("type") == "tool_use"]
    out["messages.tool_use"] = (bool(tu) and tu[0].get("name") == "get_weather"
                                and not leaked(json.dumps(tu[0].get("input"))),
                                tu[:1] or [b.get("type") for b in r.get("content", [])])
    ev = post(base, "/v1/messages", {"model": model, "max_tokens": 2048, "messages": m,
                                     "temperature": 0, "stream": True}, stream=True)
    text = "".join(e.get("delta", {}).get("text", "") for e in ev
                   if e.get("type") == "content_block_delta")
    out["messages.stream"] = (exact(text) and not leaked(text), sorted({e.get("type") for e in ev}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("--model", default="ergo")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    results = {}
    for name, fn in [("chat", chat_checks), ("responses", responses_checks),
                     ("messages", messages_checks)]:
        t0 = time.time()
        try:
            results.update(fn(a.base, a.model))
        except Exception as e:  # keep probing the other routes
            body = e.read().decode()[:300] if isinstance(e, urllib.error.HTTPError) else ""
            results[f"{name}.error"] = (False, f"{type(e).__name__}: {e} {body}")
        print(f"# {name} checks took {time.time() - t0:.1f}s", flush=True)
    for k, (ok, detail) in results.items():
        print(f"{'PASS' if ok else 'FAIL'} {k}: {json.dumps(detail)[:240]}", flush=True)
    if a.out:
        json.dump({k: {"ok": ok, "detail": d} for k, (ok, d) in results.items()},
                  open(a.out, "w"), indent=1)
    return 0 if all(ok for ok, _ in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
