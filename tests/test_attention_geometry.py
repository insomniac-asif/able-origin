import pytest
import torch

from model import AbleOrigin, OriginConfig


torch.set_num_threads(1)


def _tiny_config(*, d_model: int, n_head: int) -> OriginConfig:
    return OriginConfig(
        vocab_size=8,
        n_layer=1,
        n_head=n_head,
        d_model=d_model,
        d_ff=16,
        max_seq=8,
        dropout=0.0,
    )


@pytest.mark.parametrize("n_head", [0, -2])
def test_model_rejects_nonpositive_head_count(n_head):
    with pytest.raises(ValueError, match="n_head must be positive"):
        AbleOrigin(_tiny_config(d_model=8, n_head=n_head))


def test_model_rejects_nondivisible_model_width():
    with pytest.raises(ValueError, match="d_model must be divisible by n_head"):
        AbleOrigin(_tiny_config(d_model=7, n_head=2))


def test_model_rejects_odd_rope_head_dimension():
    with pytest.raises(ValueError, match="RoPE head dimension must be even"):
        AbleOrigin(_tiny_config(d_model=6, n_head=2))


def test_valid_even_head_dimension_runs_cpu_forward():
    model = AbleOrigin(_tiny_config(d_model=8, n_head=2))
    tokens = torch.tensor([[0, 1, 2]], dtype=torch.long, device="cpu")

    with torch.inference_mode():
        logits, loss = model(tokens)

    assert logits.shape == (1, 1, 8)
    assert torch.isfinite(logits).all()
    assert loss is None
