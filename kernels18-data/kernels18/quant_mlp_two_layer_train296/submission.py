import torch
from task import input_t, output_t

TEST_DEVICE = "cuda"


def generate_input(m: int,  n: int,  k: int,  block: int, seed: int):
    gen = torch.Generator(device=TEST_DEVICE)
    gen.manual_seed(seed)
    x = torch.randn((m, k), device=TEST_DEVICE, dtype=torch.bfloat16, generator=gen)
    block = min(block, k, n)
    c1 = torch.randint(-8, 8, (k, n), device=TEST_DEVICE, generator=gen).to(torch.int8)
    s1 = torch.rand((k // block, n), device=TEST_DEVICE, dtype=torch.bfloat16, generator=gen) * 0.02 + 0.001
    c2 = torch.randint(-8, 8, (n, k), device=TEST_DEVICE, generator=gen).to(torch.int8)
    s2 = torch.rand((n // block, k), device=TEST_DEVICE, dtype=torch.bfloat16, generator=gen) * 0.02 + 0.001
    return x, c1, s1, c2, s2, block
    return (x, c1, s1, c2, s2, block)


def ref_kernel(data):
    x, c1, s1, c2, s2, block = data
    k = x.shape[1]
    n = c1.shape[1]
    k2 = (k // block) * block
    n2 = (n // block) * block
    w1 = (c1[:k2].to(x.dtype).reshape(k2 // block, block, n) * s1[: k2 // block].unsqueeze(1)).reshape(k2, n)
    w2 = (c2[:n2].to(x.dtype).reshape(n2 // block, block, k) * s2[: n2 // block].unsqueeze(1)).reshape(n2, k)
    a = torch.nn.functional.silu(x[:, :k2] @ w1)[:, :n2]
    return a @ w2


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
