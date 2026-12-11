import numpy as np
import pytest
import torch

from attention_engine.numpy_engine import (
    NumPyAttentionEngine
)

from attention_engine.torch_engine import (
    AttentionEngine
)


def copy_numpy_weights(np_model, torch_model):

    combined = np.concatenate([
        np_model.W_Q.T,
        np_model.W_K.T,
        np_model.W_V.T
    ], axis=0)

    with torch.no_grad():

        torch_model.qkv.weight.copy_(
            torch.from_numpy(combined)
        )

        torch_model.output_projection.weight.copy_(
            torch.from_numpy(np_model.W_O.T)
        )

# check which one is better Numpy or Pytorch
@pytest.mark.parametrize(
    "causal",
    [True, False]
)
@pytest.mark.parametrize(
    "use_rope",
    [True, False]
)
@pytest.mark.parametrize(
    "padding",
    [True, False]
)
def test_numpy_torch_equivalence(
    causal,
    use_rope,
    padding
):

    rng = np.random.default_rng(42)

    np_model = NumPyAttentionEngine(
        d_model=32,
        num_heads=4,
        use_rope=use_rope
    )

    torch_model = AttentionEngine(
        d_model=32,
        num_heads=4,
        use_rope=use_rope,
        dropout=0.0
    ).double().eval()

    copy_numpy_weights(
        np_model,
        torch_model
    )

    X = rng.normal(size=(2, 6, 32))

    valid = (
        np.array([
            [1, 1, 1, 1, 1, 1],
            [0, 0, 1, 1, 1, 1]
        ], dtype=bool)
        if padding
        else None
    )

    torch_valid = (
        torch.from_numpy(valid)
        if padding
        else None
    )

    np_out, np_weights = np_model.forward(
        X,
        causal=causal,
        valid_tokens=valid
    )

    with torch.no_grad():

        torch_out, torch_weights = torch_model(
            torch.from_numpy(X),
            causal=causal,
            valid_tokens=torch_valid,
            backend="manual",
            return_weights=True
        )

        sdpa_out = torch_model(
            torch.from_numpy(X),
            causal=causal,
            valid_tokens=torch_valid,
            backend="sdpa"
        )

    np.testing.assert_allclose(
        np_out,
        torch_out.numpy(),
        rtol=1e-8,
        atol=1e-10
    )

    np.testing.assert_allclose(
        np_weights,
        torch_weights.numpy(),
        rtol=1e-8,
        atol=1e-10
    )

    torch.testing.assert_close(
        torch_out,
        sdpa_out,
        rtol=1e-8,
        atol=1e-10
    )        