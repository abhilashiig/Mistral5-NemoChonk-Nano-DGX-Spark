"""Estimate weight bytes read per decoded token (target model, batch 1) for stock / A / B / E / E32."""
import json, struct, re, collections, sys
d = sys.argv[1]
idx = json.load(open(d + "/consolidated.safetensors.index.json"))["weight_map"]
hdr = {}
for f in sorted(set(idx.values())):
    with open(d + "/" + f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]; hdr.update(json.loads(fh.read(n)))
hdr.pop("__metadata__", None)
def numel(k):
    n = 1
    for s in hdr[k]["shape"]: n *= s
    return n
names = set(hdr)
cat = collections.Counter()
for k in names:
    if k.startswith("mtp_") or not k.endswith("weight") or "qscale" in k or k.endswith("weight_scale"):
        continue
    if k.startswith(("vision", "mm_", "patch_merger", "pre_mm", "vision_language")) or "vision" in k:
        continue
    n = numel(k)
    if k == "output.weight": cat["lm_head"] += n; continue
    if k.startswith("tok_embeddings"): continue  # 1 row per token
    m = re.match(r"layers\.(\d+)\.(.*)", k)
    if not m: cat["other_bf16"] += n; continue
    rest = m.group(2)
    if rest.startswith("experts."):
        cat["routed_experts_all_fp4"] += n * 2  # U8 packs 2 fp4 values
        continue
    has_q = k.replace(".weight", ".qscale_weight") in names
    if re.match(r"attention\.(wq|wk|wv|wo_gate|wo)\.weight$", rest) and not has_q:
        cat["gdp_proj_bf16"] += n
    elif rest.startswith(("routed_expert_down_proj", "routed_expert_up_proj")):
        cat["latent_bf16"] += n
    elif rest.startswith("attention.") and has_q:
        cat["smqa_attn_mxfp8"] += n
    elif has_q:
        cat["ffn_shared_mxfp8"] += n
    elif rest.startswith("gate.weight"):
        cat["router_fp32"] += n
    else:
        cat["other_bf16"] += n
n_moe = len({re.match(r"layers\.(\d+)\.", k).group(1) for k in names if re.match(r"layers\.\d+\.experts\.", k)})
active_fp4 = cat["routed_experts_all_fp4"] * 10 / 512
GB = 1e9
fp4 = active_fp4 * (0.5 + 1 / 32) / GB
mx_smqa = cat["smqa_attn_mxfp8"] * (1 + 1 / 32) / GB
mx_ffn = cat["ffn_shared_mxfp8"] * (1 + 1 / 32) / GB
mx = mx_smqa + mx_ffn
other = (cat["other_bf16"] * 2 + cat["router_fp32"] * 4) / GB
gdp16, lat16, head16 = cat["gdp_proj_bf16"] * 2 / GB, cat["latent_bf16"] * 2 / GB, cat["lm_head"] * 2 / GB
gdp8, lat8, head8 = [x / 2 * (1 + 1 / 32) for x in (gdp16, lat16, head16)]
i4_fn = lambda numel_cnt, g: numel_cnt * (0.5 + 4 / g) / GB
i4_target = cat["ffn_shared_mxfp8"] + cat["gdp_proj_bf16"] + cat["lm_head"]
print({k: f"{v / 1e9:.3f}B params" for k, v in cat.items()}, "moe layers", n_moe)
print(f"routed experts active (10/512, fp4) {fp4:.2f} GB | mxfp8 trunk {mx:.2f} GB (smqa {mx_smqa:.2f} + ffn/shared {mx_ffn:.2f}) | other bf16/fp32 {other:.2f} GB")
print(f"GDP proj bf16 {gdp16:.2f} -> mxfp8 {gdp8:.2f} | latent {lat16:.2f} -> {lat8:.2f} | lm_head {head16:.2f} -> {head8:.2f}")
base = fp4 + mx + other
var_e16 = fp4 + other + mx_smqa + lat8 + i4_fn(i4_target, 16)
var_e32 = fp4 + other + mx_smqa + lat8 + i4_fn(i4_target, 32)
print(f"stock {base + gdp16 + lat16 + head16:.2f} GB/token | A {base + gdp8 + lat8 + head16:.2f} | B {base + gdp8 + lat8 + head8:.2f} | E(g16) {var_e16:.2f} | E32(g32) {var_e32:.2f}")
