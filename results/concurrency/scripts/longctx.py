#!/usr/bin/env python3
"""longctx.py - cold prefill and max-context needle for NemoChonk Nano on one DGX Spark.

  longctx.py prefill [--base http://localhost:8000] [--sizes 8192,32768,131072,524288] [--reps 2,2,1,1]
  longctx.py needle  [--base http://localhost:8000] [--tokens 1048100] [--depth 0.5] [--max-tokens 400]

Cold = every prompt is new random text with a unique nonce at the very start AND a unique cache_salt, so nothing can
come from the prefix cache. Prompt lengths are calibrated with the server's /tokenize (chat template included).
Prefill time = wall time of a max_tokens=1 streaming request (prefill + 1 token; same method as eval/prefill.py).

RAM watch (optional, read-only): while a run is in flight, "available" from `free -m` is read every 2 s, and if it
drops under --min-avail-mib the request is aborted (socket closed -> vLLM aborts it) and the run is marked
ABORTED_LOW_RAM. Where `free` is read:
  --ssh TARGET   on the server over ssh (TARGET = anything `ssh` accepts, e.g. user@host; BatchMode, your ssh config)
  (no --ssh)     on this machine, if --base points at localhost and `free` exists; otherwise the watch is off.
Based on eval/prefill.py and eval/needle.py in this repo (same filler vocab / sentences).
"""
import sys, json, time, random, argparse, threading, subprocess, socket, http.client, uuid, re, os, shutil, urllib.request, urllib.parse
ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["prefill", "needle"])
ap.add_argument("--base", default="http://localhost:8000"); ap.add_argument("--model", default="nemochonk-nano")
ap.add_argument("--sizes", default="8192,32768,131072,524288"); ap.add_argument("--reps", default="2,2,1,1")
ap.add_argument("--tokens", type=int, default=1048100); ap.add_argument("--depth", type=float, default=0.5); ap.add_argument("--max-tokens", type=int, default=400)
ap.add_argument("--min-avail-mib", type=int, default=10240)
ap.add_argument("--ssh", dest="remote", default="", help="read `free -m` on this ssh target during runs (default: local if --base is localhost, else off)")
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "raw"))
a = ap.parse_args(); BASE = a.base.rstrip("/")
_u = urllib.parse.urlsplit(BASE); HOST = _u.hostname; PORT = _u.port or (443 if _u.scheme == "https" else 80)
CONN = http.client.HTTPSConnection if _u.scheme == "https" else http.client.HTTPConnection
if a.remote:
    RAM_CMD = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", a.remote]
elif HOST in ("localhost", "127.0.0.1", "::1") and shutil.which("free"):
    RAM_CMD = ["sh", "-c"]
else:
    RAM_CMD = None
    print("note: RAM watch off (no --ssh, and the server is not localhost or this machine has no `free`); no low-RAM abort", flush=True)

def post(path, body, timeout=600):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))
def count(text):
    return post("/tokenize", {"model": a.model, "messages": [{"role": "user", "content": text}]})["count"]
def metric(name):
    txt = urllib.request.urlopen(BASE + "/metrics", timeout=10).read().decode()
    m = re.search(r"^" + re.escape(name) + r"\{[^}]*\}\s+([-0-9.eE+]+)$", txt, re.M); return float(m.group(1)) if m else None

class RamWatch(threading.Thread):
    """reads `free -m` available (MiB) every 2 s (locally or via one ssh session); calls on_low() once if under the floor"""
    def __init__(s, on_low, secs=2400):
        super().__init__(daemon=True); s.on_low = on_low; s.rows = []; s.fired = False; s.p = None
        if RAM_CMD:
            s.p = subprocess.Popen(RAM_CMD + [f"for i in $(seq 1 {secs // 2}); do echo $(date +%s) $(free -m | awk '/^Mem:/{{print $7}}'); sleep 2; done"],
                                   stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    def run(s):
        if not s.p: return
        for line in s.p.stdout:
            try: t, av = line.split(); av = int(av)
            except ValueError: continue
            s.rows.append((float(t), av))
            if av < a.min_avail_mib and not s.fired: s.fired = True; s.on_low(av)
    def close(s):
        try: s.p and s.p.terminate()
        except Exception: pass
    def min_avail(s): return min((r[1] for r in s.rows), default=None)

class KvWatch(threading.Thread):
    def __init__(s): super().__init__(daemon=True); s.stop = False; s.rows = []
    def run(s):
        while not s.stop:
            try: s.rows.append((time.time(), metric("vllm:kv_cache_usage_perc"), metric("vllm:num_requests_running")))
            except Exception: pass
            time.sleep(3)

def stream(text, max_tokens, effort="low"):
    """streaming chat request with an abortable socket. returns dict with timing, usage, content"""
    body = {"model": a.model, "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens, "temperature": 0.0,
            "stream": True, "stream_options": {"include_usage": True}, "reasoning_effort": effort, "cache_salt": uuid.uuid4().hex}
    data = json.dumps(body).encode()
    conn = CONN(HOST, PORT, timeout=7200)
    state = {"aborted": None}
    def on_low(av):
        state["aborted"] = f"ABORTED_LOW_RAM (available {av} MiB)"; print(f"!! RAM available {av} MiB < floor, aborting request", flush=True)
        try: conn.sock.shutdown(socket.SHUT_RDWR)
        except Exception: pass
    rw = RamWatch(on_low); rw.start(); kw = KvWatch(); kw.start()
    t0 = time.time(); t_first = None; usage = {}; content = []; reasoning = []; fin = None; err = None
    try:
        conn.request("POST", "/v1/chat/completions", body=data, headers={"Content-Type": "application/json"})
        r = conn.getresponse()
        if r.status != 200: err = f"HTTP {r.status}: {r.read()[:300]!r}"
        else:
            for raw in r:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"): continue
                d = line[5:].strip()
                if d == "[DONE]": break
                j = json.loads(d)
                if j.get("usage"): usage = j["usage"]
                for ch in j.get("choices", []):
                    dl = ch.get("delta", {})
                    if (dl.get("content") or dl.get("reasoning")) and t_first is None: t_first = time.time()
                    if dl.get("content"): content.append(dl["content"])
                    if dl.get("reasoning"): reasoning.append(dl["reasoning"])
                    if ch.get("finish_reason"): fin = ch["finish_reason"]
    except Exception as e:
        err = state["aborted"] or f"{type(e).__name__}: {e}"
    t_end = time.time(); kw.stop = True; rw.close(); conn.close()
    return {"wall_s": round(t_end - t0, 2), "ttft_s": round(t_first - t0, 2) if t_first else None, "usage": usage, "finish": fin, "error": err or state["aborted"],
            "content": "".join(content), "reasoning": "".join(reasoning), "ram_min_avail_mib": rw.min_avail(), "ram_rows": rw.rows,
            "kv_usage_max": max((x[1] for x in kw.rows if x[1] is not None), default=None), "kv_rows": kw.rows}

def free_now():
    if not RAM_CMD: return None
    out = subprocess.run(RAM_CMD + ["free -m | awk '/^Mem:/{print $7}'"], capture_output=True, text=True, timeout=30).stdout.strip()
    return int(out) if out.isdigit() else None

WORDS = ("the model reads a long document about distributed systems memory bandwidth cache coherence scheduling "
         "kernels tokens experts routing attention sparse indexer state recurrence latency throughput server request "
         "queue batch prefill decode graph capture driver firmware rack cable power thermal fan sensor log metric").split()
def make_prefill_prompt(n_tokens):
    rnd = random.Random(time.time_ns()); n_words = int(n_tokens / 1.25); nonce = uuid.uuid4().hex
    for _ in range(8):
        words = [rnd.choice(WORDS) for _ in range(n_words)]
        text = f"[doc {nonce}] " + " ".join(" ".join(words[i:i + 12]).capitalize() + "." for i in range(0, len(words), 12)) + "\n\nIn one word, what is this document about?"
        cnt = count(text)
        if abs(cnt - n_tokens) / n_tokens < 0.01: return text, cnt
        n_words = int(n_words * n_tokens / cnt)
    return text, cnt

TOPICS = ["The warehouse inventory was counted twice before the audit.", "Rain moved east across the valley by noon.",
          "The committee postponed the vote until the next session.", "A courier delivered three boxes to the north office.",
          "The library extended its weekend opening hours.", "Engineers replaced the cooling pump on the second floor.",
          "The orchard harvest came in slightly above forecast.", "Traffic on the bridge was light all afternoon."]

os.makedirs(a.out, exist_ok=True)
if a.mode == "prefill":
    res = []
    for n, reps in zip([int(x) for x in a.sizes.split(",")], [int(x) for x in a.reps.split(",")]):
        for rep in range(reps):
            text, cnt = make_prefill_prompt(n)
            av0 = free_now(); run0 = metric("vllm:num_requests_running")
            r = stream(text, 1)
            pt = r["usage"].get("prompt_tokens") or cnt
            row = {"target": n, "rep": rep + 1, "prompt_tokens": pt, "wall_s": r["wall_s"], "ttft_s": r["ttft_s"], "prefill_tok_s": round(pt / r["wall_s"], 1) if not r["error"] else None,
                   "error": r["error"], "ram_avail_before_mib": av0, "ram_min_avail_mib": r["ram_min_avail_mib"], "kv_usage_max": r["kv_usage_max"], "running_before": run0,
                   "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
            res.append(row)
            print(f"prompt {pt:8d} tok  cold prefill {r['wall_s']:7.2f} s = {row['prefill_tok_s']} tok/s  (target {n}, run {rep + 1}) RAM avail before {av0} MiB, min {r['ram_min_avail_mib']} MiB, KV max {r['kv_usage_max']}, running before {run0}  {r['error'] or ''}", flush=True)
            json.dump(res, open(os.path.join(a.out, "prefill_cold.json"), "w"), indent=1)
            time.sleep(3)
else:
    rnd = random.Random(time.time_ns())
    code = f"{rnd.randint(1000, 9999)}-{rnd.choice(['ORCHID', 'BASALT', 'COMET', 'TUNDRA', 'MAPLE', 'QUARTZ'])}"
    needle = f"IMPORTANT: The secret access code for the vault is {code}."
    q = "\n\nWhat is the secret access code for the vault? Reply with the code only."
    head = f"[archive {uuid.uuid4().hex}]\n"
    def build(nsent):
        sents = [rnd.choice(TOPICS) for _ in range(nsent)]
        sents.insert(int(nsent * a.depth), needle)
        return sents
    def join(sents): return head + "\n".join(" ".join(sents[i:i + 200]) for i in range(0, len(sents), 200)) + q
    per = count(" ".join(rnd.choice(TOPICS) for _ in range(2000))) / 2000.0
    nsent = int(a.tokens / per); sents = build(nsent); cnt = count(join(sents)); t_cal = time.time()
    for _ in range(4):
        if cnt <= a.tokens and a.tokens - cnt < 40: break
        delta = int((cnt - a.tokens) / per) + (1 if cnt > a.tokens else -1)
        if delta > 0:   # remove filler (never the needle)
            idx = sents.index(needle); keep = [s for i, s in enumerate(sents) if i == idx or i < len(sents) - delta - (1 if idx >= len(sents) - delta else 0)]
            sents = keep if needle in keep else keep[:-1] + [needle]
        else:
            sents = sents + [rnd.choice(TOPICS) for _ in range(-delta)]
        cnt = count(join(sents))
    text = join(sents); pos = sents.index(needle) / len(sents)
    print(f"needle prompt: {cnt} tokens by /tokenize (target <= {a.tokens}), needle at depth {pos:.3f}, code {code}, max_tokens {a.max_tokens}, "
          f"prompt+max = {cnt + a.max_tokens} of 1,048,576; RAM avail now {free_now()} MiB; running {metric('vllm:num_requests_running')}", flush=True)
    r = stream(text, a.max_tokens)
    ok = code in r["content"]
    row = {"prompt_tokens": r["usage"].get("prompt_tokens") or cnt, "tokenize_count": cnt, "max_tokens": a.max_tokens, "depth": round(pos, 3), "expected": code,
           "got": r["content"].strip()[:120], "reasoning": r["reasoning"][:400], "result": ("PASS" if ok else "FAIL") if not r["error"] else r["error"],
           "ttft_s": r["ttft_s"], "wall_s": r["wall_s"], "usage": r["usage"], "finish": r["finish"], "ram_min_avail_mib": r["ram_min_avail_mib"],
           "kv_usage_max": r["kv_usage_max"], "ram_rows": r["ram_rows"], "kv_rows": r["kv_rows"], "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(row, open(os.path.join(a.out, f"needle_{row['prompt_tokens']}.json"), "w"), indent=1)
    print(f"prompt {row['prompt_tokens']} tok, depth {row['depth']}, TTFT {r['ttft_s']} s, total {r['wall_s']} s, expected {code}, got {row['got'][:60]!r} -> {row['result']}; "
          f"RAM min avail {r['ram_min_avail_mib']} MiB, KV usage max {r['kv_usage_max']}", flush=True)
