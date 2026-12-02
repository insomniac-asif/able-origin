"""Tiny CPU-only RoPE checks; no model, checkpoint, corpus, or training."""
import math

import pytest
import torch

from model import apply_rope, build_rope_cache


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("seq_len,head_dim", [(1, 2), (4, 4), (3, 8)])
def test_cache_shape_and_position_zero(seq_len, head_dim):
    cos, sin = build_rope_cache(seq_len, head_dim, 100.0, device="cpu")

    for cache in (cos, sin):
        assert cache.shape == (seq_len, head_dim // 2)
        assert cache.device.type == "cpu"
    torch.testing.assert_close(cos[0], torch.ones_like(cos[0]), rtol=0, atol=0)
    torch.testing.assert_close(sin[0], torch.zeros_like(sin[0]), rtol=0, atol=0)


def test_position_zero_is_identity_for_every_batch_and_head():
    x = torch.arange(-8, 8, dtype=torch.float32, device="cpu").reshape(2, 2, 1, 4)
    cos, sin = build_rope_cache(3, 4, 100.0, device="cpu")

    rotated = apply_rope(x, cos, sin)

    torch.testing.assert_close(rotated, x, rtol=0, atol=0)


def test_first_nonzero_position_matches_hand_computed_rotation():
    x = torch.tensor([[[[2., -3., 5., 7.], [2., -3., 5., 7.]]]], device="cpu")
    cos, sin = build_rope_cache(2, 4, 100.0, device="cpu")

    rotated = apply_rope(x, cos, sin)

    # At position 1, base 100 and width 4 give pair angles 1 and 1/10 radian.
    c, s = math.cos(1.0), math.sin(1.0)
    c_slow, s_slow = math.cos(0.1), math.sin(0.1)
    expected = torch.tensor([
        2 * c + 3 * s, 2 * s - 3 * c,
        5 * c_slow - 7 * s_slow, 5 * s_slow + 7 * c_slow,
    ], dtype=x.dtype, device="cpu")
    torch.testing.assert_close(rotated[0, 0, 1], expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("shape", [(1, 1, 1, 2), (2, 3, 3, 4), (1, 2, 4, 8)])
def test_pairwise_norms_shape_and_dtype_with_longer_cache(shape, dtype):
    batch, heads, seq_len, head_dim = shape
    # Match attention's transposed layout, including noncontiguous multi-head inputs.
    x = (torch.arange(math.prod(shape), dtype=dtype, device="cpu") - 7) / 8
    x = x.reshape(batch, seq_len, heads, head_dim).transpose(1, 2)
    original = x.clone()
    cos, sin = build_rope_cache(seq_len + 2, head_dim, 100.0, device="cpu")

    rotated = apply_rope(x, cos, sin)

    assert rotated.shape == x.shape
    assert rotated.dtype == x.dtype
    assert rotated.device == x.device
    torch.testing.assert_close(x, original, rtol=0, atol=0)
    pairs_shape = (batch, heads, seq_len, head_dim // 2, 2)
    expected_norms = original.reshape(pairs_shape).square().sum(dim=-1)
    actual_norms = rotated.reshape(pairs_shape).square().sum(dim=-1)
    torch.testing.assert_close(actual_norms, expected_norms, rtol=2e-6, atol=2e-6)
