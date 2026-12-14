import torch
from task import input_t, output_t

TEST_DEVICE = "cuda"


def generate_input(m: int,  k: int,  n: int, seed: int):
    gen = torch.Generator(device=TEST_DEVICE)
    gen.manual_seed(seed)
    gen = torch.Generator(device=TEST_DEVICE)
    gen.manual_seed(seed)
    x = torch.randn((m, k), device=TEST_DEVICE, dtype=torch.float32, generator=gen)
    kb = k // 32
    blocks = torch.randint(0, 16, (kb, n, 16), device=TEST_DEVICE, generator=gen).to(torch.uint8)
    scales = torch.randint(0, 256, (kb, n), device=TEST_DEVICE, generator=gen).to(torch.uint8)
    return x, blocks, scales
    return (x, blocks, scales)


def ref_kernel(data):
    x, blocks, scales = data
    k = x.shape[1]
    kb = k // 32
    e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], device=x.device, dtype=x.dtype)
    b = blocks[:kb].to(torch.long)
    s = scales[:kb].to(torch.long)
    sign = torch.where((s & 0x80) != 0, -1.0, 1.0)
    exp = (s >> 3) & 0xF
    man = s & 0x7
    scale = torch.where(exp == 0, (man / 8.0) * (2.0 ** -6), (1.0 + man / 8.0) * (2.0 ** (exp - 7))) * sign
    w = (e2m1[b] * scale.unsqueeze(-1)).permute(0, 2, 1).reshape(kb * 32, -1)
    return x[:, : kb * 32] @ w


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
