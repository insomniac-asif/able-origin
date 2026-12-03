from unittest.mock import patch

import pytest
import torch

from model import AbleOrigin, OriginConfig


torch.set_num_threads(1)


@pytest.fixture
def tiny_model():
    config = OriginConfig(
        vocab_size=8,
        n_layer=1,
        n_head=1,
        d_model=8,
        d_ff=16,
        max_seq=8,
    )
    return AbleOrigin(config)


def test_generate_restores_eval_mode(tiny_model):
    tiny_model.eval()

    tiny_model.generate(
        torch.tensor([[0]], dtype=torch.long, device="cpu"),
        max_new_tokens=0,
    )

    assert tiny_model.training is False


def test_generate_restores_training_mode(tiny_model):
    tiny_model.train()

    tiny_model.generate(
        torch.tensor([[0]], dtype=torch.long, device="cpu"),
        max_new_tokens=0,
    )

    assert tiny_model.training is True


@pytest.mark.parametrize("training", [False, True])
def test_generate_restores_mode_when_forward_raises(tiny_model, training):
    tiny_model.train(training)

    with patch.object(
        tiny_model,
        "forward",
        side_effect=RuntimeError("synthetic forward failure"),
    ):
        with pytest.raises(RuntimeError, match="synthetic forward failure"):
            tiny_model.generate(
                torch.tensor([[0]], dtype=torch.long, device="cpu"),
                max_new_tokens=1,
            )

    assert tiny_model.training is training
