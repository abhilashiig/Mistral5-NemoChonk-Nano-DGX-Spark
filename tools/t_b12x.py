"""b12x MXFP8 linear (SM12x native) vs BF16 cuBLAS at decode shapes."""
import torch
from vllm.utils.b12x import get_b12x_mxfp8_linear
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize
torch.set_default_dtype(torch.bfloat16)
mx = get_b12x_mxfp8_linear()
print("b12x module:", mx, "supported:", mx is not None and mx.is_supported())
def bench(fn, it=30):
    for _ in range(5): fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(it): fn()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / it * 1e3
for (N, K, name) in [(18432, 3072, "gdp wqkv_gate"), (3072, 1536, "gdp wo"), (4096, 3072, "shared w1"), (262144, 3072, "lm_head"), (768, 3072, "latent down"), (3072, 768, "latent up")]:
    R = max(2, min(8, int(2e9 // (N * K * 2))))
    ws16 = [torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02 for _ in range(R)]
    packs = []
    for w in ws16:
        wq, s = mxfp8_e4m3_quantize(w, is_sf_swizzled_layout=False)
        packs.append(mx.pack_weight(wq, s))
    i = [0]
    def nxt(): i[0] = (i[0] + 1) % R; return i[0]
    for M in (1, 4, 16):
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        t16 = bench(lambda: x @ ws16[nxt()].t())
        tb = bench(lambda: mx.mm(x, packs[nxt()], bias=None, expected_m=M))
        ref = x.float() @ ws16[0].float().t(); out = mx.mm(x, packs[0], bias=None, expected_m=M).float()
        err = ((out - ref).norm() / ref.norm()).item()
        print(f"{name:13s} N={N:6d} K={K:4d} M={M:2d}: bf16 {t16:7.1f}us {N*K*2/t16/1e3:4.0f}GB/s | b12x mxfp8 {tb:7.1f}us {N*K*1.03/tb/1e3:4.0f}GB/s  relerr {err:.4f}", flush=True)
    del ws16, packs; torch.cuda.empty_cache()
