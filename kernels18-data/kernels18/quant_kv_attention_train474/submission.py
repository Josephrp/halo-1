import torch
from task import input_t, output_t

TEST_DEVICE = "cuda"


def generate_input(seq: int,  head_dim: int,  block: int, seed: int):
    gen = torch.Generator(device=TEST_DEVICE)
    gen.manual_seed(seed)
    q = torch.randn((seq, head_dim), device=TEST_DEVICE, dtype=torch.float32, generator=gen)
    block = min(block, seq)
    kc = torch.randint(-8, 8, (seq, head_dim), device=TEST_DEVICE, generator=gen).to(torch.int8)
    ks = torch.rand((seq // block, 1), device=TEST_DEVICE, dtype=torch.float32, generator=gen) * 0.02 + 0.001
    vc = torch.randint(-8, 8, (seq, head_dim), device=TEST_DEVICE, generator=gen).to(torch.int8)
    vs = torch.rand((seq // block, 1), device=TEST_DEVICE, dtype=torch.float32, generator=gen) * 0.02 + 0.001
    return q, kc, ks, vc, vs, block
    return (q, kc, ks, vc, vs, block)


def ref_kernel(data):
    q, kc, ks, vc, vs, block = data
    seq, head_dim = q.shape
    sb = (seq // block) * block
    kb = sb // block
    k = (kc[:sb].to(q.dtype).reshape(kb, block, head_dim) * ks[:kb]).reshape(sb, head_dim)
    v = (vc[:sb].to(q.dtype).reshape(kb, block, head_dim) * vs[:kb]).reshape(sb, head_dim)
    scores = (q[:sb] @ k.T) / (head_dim ** 0.5)
    return torch.softmax(scores, dim=-1) @ v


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
