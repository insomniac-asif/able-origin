"""Tiny CPU-only sampling checks; no checkpoint, corpus, or training."""
from unittest.mock import patch

import pytest
import torch

from model import AbleOrigin, OriginConfig


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def tiny_model():
    with torch.device("cpu"):
        return AbleOrigin(OriginConfig(
            vocab_size=8, n_layer=1, n_head=1, d_model=8, d_ff=16, max_seq=8,
        ))


def sampling_probs(tiny_model, logits, top_k):
    prompt = torch.zeros((logits.size(0), 1), dtype=torch.long, device="cpu")
    with patch.object(tiny_model, "forward", return_value=(logits[:, None, :], None)), \
            patch("torch.multinomial", return_value=prompt.clone()) as sample:
        tiny_model.generate(prompt, max_new_tokens=1, temperature=1.0, top_k=top_k)
    sample.assert_called_once()
    return sample.call_args.args[0]


def test_default_top_k_appends_valid_token_for_tiny_vocabulary(tiny_model):
    prompt = torch.tensor([[1, 2]], dtype=torch.long, device="cpu")

    generated = tiny_model.generate(prompt, max_new_tokens=1)

    assert generated.shape == (1, 3)
    assert generated.device.type == "cpu"
    assert generated.dtype == prompt.dtype
    assert torch.equal(generated[:, :-1], prompt)
    assert 0 <= generated[0, -1].item() < 8


@pytest.mark.parametrize("top_k,kept", [
    (1, [[6], [0]]),
    (3, [[4, 6, 7], [0, 1, 2]]),
    (8, [list(range(8)), list(range(8))]),
    (50, [list(range(8)), list(range(8))]),
])
def test_positive_top_k_filters_each_batch_row(tiny_model, top_k, kept):
    logits = torch.tensor([
        [0., 3., 1., 2., 6., 4., 7., 5.],
        [7., 6., 5., 4., 3., 2., 1., 0.],
    ], device="cpu")

    probs = sampling_probs(tiny_model, logits, top_k)

    expected = torch.zeros_like(logits)
    for row, tokens in enumerate(kept):
        expected[row, tokens] = torch.softmax(logits[row, tokens], dim=-1)
    torch.testing.assert_close(probs, expected)


@pytest.mark.parametrize("top_k", [0, None])
def test_zero_and_none_disable_filtering(tiny_model, top_k):
    logits = torch.arange(8, dtype=torch.float32, device="cpu")[None, :]

    with patch("torch.topk", side_effect=AssertionError("filtering must be disabled")):
        probs = sampling_probs(tiny_model, logits, top_k)

    torch.testing.assert_close(probs, torch.softmax(logits, dim=-1))
    assert torch.all(probs > 0)


def test_negative_top_k_is_rejected_before_forward(tiny_model):
    prompt = torch.tensor([[1]], dtype=torch.long, device="cpu")

    with patch.object(tiny_model, "forward", wraps=tiny_model.forward) as forward:
        with pytest.raises(ValueError, match="top_k"):
            tiny_model.generate(prompt, max_new_tokens=1, top_k=-1)
    forward.assert_not_called()


def test_top_k_preserves_ties_at_the_threshold(tiny_model):
    logits = torch.tensor([[0., 1., 2., 3., 4., 6., 6., 7.]], device="cpu")

    probs = sampling_probs(tiny_model, logits, top_k=2)

    expected = torch.zeros_like(logits)
    expected[:, 5:] = torch.softmax(logits[:, 5:], dim=-1)
    torch.testing.assert_close(probs, expected)
