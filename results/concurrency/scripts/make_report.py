#!/usr/bin/env python3
"""make_report.py - tables.md + the 2 PNG charts in charts/ from raw/*.json (written by bench_sweep.py and longctx.py). Needs matplotlib and numpy."""
import json, os, glob
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = os.path.join(B, "raw")
LV = [1, 2, 4, 8, 16]
S = {c: json.load(open(f"{R}/sweep_t0_c{c}.json")) for c in LV if os.path.exists(f"{R}/sweep_t0_c{c}.json")}
X = {t: json.load(open(f"{R}/sweep_{t}_c1.json")) for t in ("t03", "high") if os.path.exists(f"{R}/sweep_{t}_c1.json")}
CATS = list(S[1]["summary"].keys())
f = lambda v, n=1: "-" if v is None else (f"{v:,.{n}f}")
L = []
L.append("### Aggregate vs concurrency (30 real prompts, temp 0, reasoning_effort low, max_tokens 600, C copies of the list in flight)\n")
L.append("| Concurrency | Requests | Aggregate tok/s (all C busy) | Aggregate tok/s (whole level) | Per-stream tok/s (median) | Per-stream p10 | TTFT median s | TTFT p90 s | First answer token median s | MTP accept len | Auto score | Running during window (mean/min/max) |")
L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
for c, d in S.items():
    rw = d["running_in_steady_window"]
    L.append(f"| C{c} | {d['n_requests']} | **{f(d['agg_tok_s_steady'])}** | {f(d['agg_tok_s_wall'])} | **{f(d['per_stream_decode_med_tok_s'])}** | {f(d['per_stream_decode_p10_tok_s'])} | {f(d['ttft_med_s'],2)} | {f(d['ttft_p90_s'],2)} | {f(d['ttfa_med_s'],2)} | {f(d['mtp']['mean_acceptance_length'],2)} | {f(d['auto_score'],3)} | {rw['mean']}/{rw['min']:.0f}/{rw['max']:.0f} |")
L.append("\n### Per-stream throughput by category (median decode tok/s per request) x concurrency\n")
L.append("| Category | " + " | ".join(f"C{c}" for c in S) + " | C16 vs C1 |")
L.append("|---|" + "---|" * (len(S) + 1))
for cat in CATS:
    vals = [S[c]["summary"][cat]["decode_med_tok_s"] for c in S]
    L.append(f"| {cat} | " + " | ".join(f(v) for v in vals) + f" | {vals[-1] / vals[0]:.2f}x |")
L.append("\n### TTFT median by category (s) x concurrency\n")
L.append("| Category | prompt tokens (median) | " + " | ".join(f"C{c}" for c in S) + " |")
L.append("|---|---|" + "---|" * len(S))
for cat in CATS:
    pt = sorted(r["prompt_tokens"] for r in S[1]["items"] if r["category"] == cat)[len([1 for r in S[1]["items"] if r["category"] == cat]) // 2]
    L.append(f"| {cat} | {pt:,} | " + " | ".join(f(S[c]["summary"][cat]["ttft_med_s"], 2) for c in S) + " |")
L.append("\n### Auto score by category x concurrency (graded output; 600-token cap includes reasoning)\n")
L.append("| Category | " + " | ".join(f"C{c}" for c in S) + " | length-capped at C1 |")
L.append("|---|" + "---|" * (len(S) + 1))
for cat in CATS:
    L.append(f"| {cat} | " + " | ".join(f(S[c]["summary"][cat]["auto_score"], 2) for c in S) + f" | {S[1]['summary'][cat]['length_capped']} of {S[1]['summary'][cat]['n']} |")
L.append("\n### MTP (3 draft tokens) acceptance from /metrics counter deltas\n")
L.append("| Run | Drafts | Draft tokens | Accepted | Draft acceptance | Mean acceptance length | Per position (1st/2nd/3rd) |")
L.append("|---|---|---|---|---|---|---|")
for name, d in [(f"C{c} t0" , S[c]) for c in S] + [(f"C1 {k}", v) for k, v in X.items()]:
    m = d["mtp"]; L.append(f"| {name} | {m['drafts']:,} | {m['draft_tokens']:,} | {m['accepted_tokens']:,} | {m['draft_acceptance_rate']} | {m['mean_acceptance_length']} | {' / '.join(str(p) for p in m['per_position_acceptance'])} |")
L.append("\n### C1 variants\n")
L.append("| Run | Prompts | max_tokens | Per-stream tok/s (median) | Aggregate tok/s | TTFT median s | First answer token median s | Completion tokens median | Reasoning tokens median | Auto score |")
L.append("|---|---|---|---|---|---|---|---|---|---|")
def rmed(d):
    v = sorted(r["reasoning_tokens"] or 0 for r in d["items"]); return v[len(v) // 2]
for name, d in [("temp 0, effort low (headline)", S[1])] + [({"t03": "temp 0.3, effort low", "high": "temp 0, effort high (thinking)"}[k], v) for k, v in X.items()]:
    L.append(f"| {name} | {d['n_requests']} | {d['max_tokens']} | {f(d['per_stream_decode_med_tok_s'])} | {f(d['agg_tok_s_wall'])} | {f(d['ttft_med_s'],2)} | {f(d['ttfa_med_s'],2)} | {d['completion_tokens_med']:.0f} | {rmed(d)} | {f(d['auto_score'],3)} |")
pf = f"{R}/prefill_cold.json"
if os.path.exists(pf):
    L.append("\n### Cold prefill (unique prompt + unique cache_salt, max_tokens 1)\n")
    L.append("| Prompt tokens | Time s | Prefill tok/s | RAM available min (GiB) | Note |"); L.append("|---|---|---|---|---|")
    for r in json.load(open(pf)):
        L.append(f"| {r['prompt_tokens']:,} | {f(r['wall_s'],2)} | {f(r['prefill_tok_s'],0)} | {f((r['ram_min_avail_mib'] or 0) / 1024,1)} | {r['error'] or ''} |")
for nf in sorted(glob.glob(f"{R}/needle_*.json")):
    r = json.load(open(nf))
    L.append(f"\n### Needle: {r['prompt_tokens']:,} prompt tokens + max_tokens {r['max_tokens']} = {r['prompt_tokens'] + r['max_tokens']:,} of 1,048,576\n")
    L.append(f"- depth {r['depth']}, expected `{r['expected']}`, got `{r['got'][:60]}` -> **{r['result']}**; time to first token {r['ttft_s']} s, total {r['wall_s']} s "
             f"(~{r['prompt_tokens'] / r['ttft_s']:,.0f} tok/s average prefill), RAM available min {f((r['ram_min_avail_mib'] or 0) / 1024,1)} GiB, KV pool usage peak {f((r['kv_usage_max'] or 0) * 100,1)}%")
open(os.path.join(B, "tables.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))

# ------------------------------------------------------------------ charts
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
fam = next((n for n in ["Helvetica Neue", "Helvetica", "Arial"] if any(n == x.name for x in font_manager.fontManager.ttflist)), "DejaVu Sans")
plt.rcParams.update({"font.family": fam, "font.size": 12, "axes.edgecolor": "#c8c8c8", "axes.linewidth": 0.8, "xtick.color": "#666666", "ytick.color": "#666666",
                     "axes.labelcolor": "#191919", "text.color": "#191919", "figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff"})
BLUE, ORANGE, TXT2 = "#257de0", "#f47230", "#666666"
os.makedirs(os.path.join(B, "charts"), exist_ok=True)
cs = list(S.keys()); agg = [S[c]["agg_tok_s_steady"] for c in cs]; per = [S[c]["per_stream_decode_med_tok_s"] for c in cs]
fig, ax = plt.subplots(figsize=(10, 6.2), dpi=200)
ax.plot(cs, agg, color=BLUE, lw=2.4, marker="o", ms=8, mec="white", mew=2, solid_capstyle="round", label="Aggregate (all users combined)", zorder=3)
ax.plot(cs, per, color=ORANGE, lw=2.4, marker="o", ms=8, mec="white", mew=2, solid_capstyle="round", label="Per user (median per stream)", zorder=3)
for x, ya, yp in zip(cs, agg, per):   # labels above their dots; when the two dots are close, the lower one is labeled below
    close = abs(ya - yp) < 0.12 * max(agg)
    ax.annotate(f"{ya:.0f}", (x, ya), textcoords="offset points", xytext=(0, -19 if (close and ya < yp) else 10), ha="center", fontsize=11, color="#191919", fontweight="semibold")
    ax.annotate(f"{yp:.0f}", (x, yp), textcoords="offset points", xytext=(0, -19 if (close and yp < ya) else 10), ha="center", fontsize=11, color=TXT2)
ax.set_xscale("log", base=2); ax.set_xticks(cs); ax.set_xticklabels([str(c) for c in cs]); ax.minorticks_off()
ax.set_xlabel("Concurrent users (requests in flight)"); ax.set_ylabel("Throughput (tokens/s)")
ax.set_ylim(0, max(agg) * 1.15); ax.grid(axis="y", color="#ececec", lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(loc="upper left", frameon=False, fontsize=11)
fig.suptitle("Mistral 5 Nano (NemoChonk) on one DGX Spark: throughput vs concurrency", x=0.06, ha="left", fontsize=15, fontweight="semibold")
fig.text(0.06, 0.895, "30 real prompts (code, SQL, JSON, HTML, math, reasoning, prose, stories, summaries, format), temp 0, MTP 3, reasoning effort low", fontsize=10, color=TXT2)
fig.text(0.06, 0.042, "Aggregate = all generated tokens / wall time while every user has a request going (includes prefill and the gaps between requests).", fontsize=9, color=TXT2)
fig.text(0.06, 0.017, f"vLLM fork (Mistral), INT4-g32 trunk + MXFP8 attention, MXFP4 experts, 1M context, max 16 sequences. Run {S[1]['ts_start'][:10]}.", fontsize=9, color=TXT2)
fig.subplots_adjust(left=0.09, right=0.97, top=0.85, bottom=0.155); fig.savefig(os.path.join(B, "charts", "throughput_vs_concurrency.png")); plt.close(fig)

hi = max(S.keys())
order = sorted(CATS, key=lambda c: S[1]["summary"][c]["decode_med_tok_s"])
import numpy as np
y = np.arange(len(order)); h = 0.36
fig, ax = plt.subplots(figsize=(10, 7), dpi=200)
v1 = [S[1]["summary"][c]["decode_med_tok_s"] for c in order]; vh = [S[hi]["summary"][c]["decode_med_tok_s"] for c in order]
ax.barh(y + h / 2 + 0.02, v1, height=h, color=BLUE, label="1 user", zorder=3)
ax.barh(y - h / 2 - 0.02, vh, height=h, color=ORANGE, label=f"{hi} users (each)", zorder=3)
for yy, v in zip(y, v1): ax.text(v + 0.8, yy + h / 2 + 0.02, f"{v:.0f}", va="center", fontsize=10, color="#191919")
for yy, v in zip(y, vh): ax.text(v + 0.8, yy - h / 2 - 0.02, f"{v:.0f}", va="center", fontsize=10, color=TXT2)
ax.set_yticks(y); ax.set_yticklabels([c if c not in ("sql", "json", "html") else c.upper() for c in order]); ax.tick_params(axis="y", length=0, labelcolor="#191919")
ax.set_xlabel("Per-stream throughput (tokens/s, median)"); ax.set_xlim(0, max(v1) * 1.12)
ax.grid(axis="x", color="#ececec", lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.legend(loc="lower right", frameon=False, fontsize=11)
fig.suptitle(f"Throughput per user by prompt type: 1 user vs {hi} users", x=0.06, ha="left", fontsize=15, fontweight="semibold")
fig.text(0.06, 0.915, f"Mistral 5 Nano on one DGX Spark, MTP 3, temp 0, reasoning effort low. Aggregate at {hi} users: {S[hi]['agg_tok_s_steady']:.0f} tok/s", fontsize=10, color=TXT2)
fig.subplots_adjust(left=0.12, right=0.97, top=0.86, bottom=0.09); fig.savefig(os.path.join(B, "charts", "category_c1_vs_c16.png")); plt.close(fig)
print("charts written")
