import torch
from task import input_t, output_t

TEST_DEVICE = "cuda"


def generate_input(m: int,  n: int,  k: int, seed: int):
    gen = torch.Generator(device=TEST_DEVICE)
    gen.manual_seed(seed)
    x = torch.randn((m, k), device=TEST_DEVICE, dtype=torch.bfloat16, generator=gen)
    w = torch.randn((k, n), device=TEST_DEVICE, dtype=torch.bfloat16, generator=gen)
    return x, w
    return (x, w)


def ref_kernel(data):
    x, w = data
    s = torch.clamp(x.abs().max(dim=1, keepdim=True).values / 127.0, min=1e-8)
    xq = torch.clamp(torch.round(x / s), -127, 127)
    return (xq * s) @ w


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
