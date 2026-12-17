"""Decode-shape GEMM timing on GB10: BF16 (cuBLAS) vs MXFP8 CUTLASS (FlashInfer, W8A8) vs MXFP8 Marlin (W8A16), M=1/4."""
import torch
from torch import nn
from vllm.utils import flashinfer as vf
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize, swizzle_mxfp8_scale
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import prepare_mxfp8_layer_for_marlin, apply_mxfp8_marlin_linear
torch.set_default_dtype(torch.bfloat16)
def bench(fn, it=30):
    for _ in range(5): fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(it): fn()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / it * 1e3  # us
flush = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda")
for (N, K, name) in [(18432, 3072, "gdp wqkv_gate"), (3072, 1536, "gdp wo"), (4096, 3072, "shared w1"), (3072, 4096, "shared w2"), (262144, 3072, "lm_head"), (768, 3072, "latent down"), (3072, 768, "latent up")]:
    # several weight copies so successive calls don't hit L2
    R = max(2, min(8, int(2e9 // (N * K * 2))))
    ws16 = [torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02 for _ in range(R)]
    q = [mxfp8_e4m3_quantize(w, is_sf_swizzled_layout=False) for w in ws16]
    cut = [(wq, swizzle_mxfp8_scale(s, N, K)) for wq, s in q]
    mar = []
    for wq, s in q:
        l = nn.Module(); l.weight = nn.Parameter(wq.clone(), requires_grad=False); l.weight_scale = nn.Parameter(s.clone(), requires_grad=False)
        l.output_size_per_partition, l.input_size_per_partition = N, K
        mar.append(l)
    for M in (1, 4):
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        i = [0]
        def nxt(): i[0] = (i[0] + 1) % R; return i[0]
        t16 = bench(lambda: x @ ws16[nxt()].t())
        def f8():
            wq, s = cut[nxt()]
            xq, xs = mxfp8_e4m3_quantize(x, is_sf_swizzled_layout=True)
            return vf.mm_mxfp8(xq, wq.t(), xs, s, out_dtype=torch.bfloat16, backend="cutlass")
        t8 = bench(f8)
        def fm():
            l = mar[nxt()]
            return apply_mxfp8_marlin_linear(input=x, weight=l.weight, weight_scale=l.weight_scale, workspace=None, size_n=N, size_k=K, bias=None)
        tm = float("nan")
        b16, b8 = N * K * 2, N * K * 1.03125
        print(f"{name:13s} N={N:6d} K={K:4d} M={M}: bf16 {t16:7.1f}us {b16/t16/1e3:4.0f}GB/s | mxfp8-cutlass {t8:7.1f}us {b8/t8/1e3:4.0f}GB/s | mxfp8-marlin {tm:7.1f}us {b8/tm/1e3:4.0f}GB/s", flush=True)
    del ws16, q, cut, mar; torch.cuda.empty_cache()
