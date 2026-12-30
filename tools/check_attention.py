"""Exercise the node pack's grouped attention on small synthetic CUDA tensors."""
import argparse
from pathlib import Path
import runpy

import torch


@torch.inference_mode()
def check(attention, length, valid, heads, kv_heads):
    def rand(n):
        return torch.randn(length, n, 128, device="cuda", dtype=torch.bfloat16)

    q, k, v = rand(heads), rand(kv_heads), rand(kv_heads)
    sinks = torch.linspace(-3, 13, heads, device=q.device)
    result = attention(q, k, v, sinks, valid)
    if result.shape != q.shape or result.dtype != q.dtype or not torch.isfinite(result).all():
        raise RuntimeError("Invalid attention output")
    if torch.count_nonzero(result[valid:]):
        raise RuntimeError("Nonzero output in padded rows")

    # Compare the first, middle and last real row of each head with FP32 attention.
    rows = [0, valid // 2, valid - 1]
    worst = 0.0
    for h in range(heads):
        g = h // (heads // kv_heads)
        logits = q[rows, h].float() @ k[:valid, g].float().T / 128**0.5
        with_sink = torch.cat([logits, sinks[h].expand(len(rows), 1)], dim=1)
        ref = with_sink.softmax(-1)[:, :-1] @ v[:valid, g].float()
        actual = result[rows, h].float()
        torch.testing.assert_close(actual, ref, atol=0.004, rtol=0.015)
        worst = max(worst, (actual - ref).abs().max().item())
    print(f"PASS: {valid} rows, {heads} heads, max sampled absolute error {worst:.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("node", type=Path, help="Trusted ComfyUI-MAGI2-Atomic checkout")
    args = parser.parse_args()
    target = args.node / "backend" / "attention.py"
    if not target.is_file():
        parser.error(f"Missing {target}")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("This test needs a CUDA GPU with BF16 support.")
    print(f"PyTorch {torch.__version__} on {torch.cuda.get_device_name()}")
    print("Flash Attention compiled:", torch.backends.cuda.is_flash_attention_available())
    module = runpy.run_path(str(target))
    module["backend"].set("Flash H8")
    attention = module["dispatch"](None)
    torch.manual_seed(231)
    check(attention, 224, 197, 16, 2)
    check(attention, 160, 141, 12, 3)


if __name__ == "__main__":
    main()
