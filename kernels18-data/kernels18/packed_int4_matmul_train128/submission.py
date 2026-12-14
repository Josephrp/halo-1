import torch
from task import input_t, output_t

TEST_DEVICE = "cuda"


def generate_input(m: int,  n: int,  k: int,  block: int, seed: int):
    gen = torch.Generator(device=TEST_DEVICE)
    gen.manual_seed(seed)
    x = torch.randn((m, k), device=TEST_DEVICE, dtype=torch.bfloat16, generator=gen)
    block = min(block, k)
    packed = torch.randint(0, 256, (k // 2, n), device=TEST_DEVICE, generator=gen).to(torch.uint8)
    scales = torch.rand((k // block, n), device=TEST_DEVICE, dtype=torch.bfloat16, generator=gen) * 0.02 + 0.001
    return x, packed, scales, block
    return (x, packed, scales, block)


def ref_kernel(data):
    x, packed, scales, block = data
    k = x.shape[1]
    k2 = (k // block) * block
    kb = k2 // block
    p = packed[: k2 // 2]
    hi = (p >> 4).to(x.dtype) - 8.0
    lo = (p & 0xF).to(x.dtype) - 8.0
    w = torch.stack((hi, lo), dim=2).reshape(k2, -1)
    w = (w.reshape(kb, block, -1) * scales[:kb].unsqueeze(1)).reshape(k2, -1)
    return x[:, :k2] @ w


def check_implementation(custom_kernel, test):
    data = generate_input(**test)
    ref = ref_kernel(data)
    out = custom_kernel(data)
    if isinstance(ref, tuple):
        if not (isinstance(out, tuple) and len(out) == len(ref)):
            return False
        return all(
            o.shape == r.shape and torch.allclose(o, r, atol=1e-3, rtol=1e-3)
            for o, r in zip(out, ref)
        )
    if not hasattr(out, "shape") or out.shape != ref.shape:
        return False  # allclose broadcasts; a wrong-shaped output must not pass
    return torch.allclose(out, ref, atol=1e-3, rtol=1e-3)


def custom_kernel(data):
    return ref_kernel(data)
