import torch

from attention_engine.torch_engine import (
    AttentionEngine
)

def test_future_gradient_is_zero():

    torch.manual_seed(42)

    model = AttentionEngine(
        d_model=16,
        num_heads=4,
        use_rope=True
    ).double().eval()

    X = torch.randn(
        1, 6, 16,
        dtype=torch.float64,
        requires_grad=True
    )

    output = model(
        X,
        causal=True
    )

    loss = output[:, :3].square().sum()

    loss.backward()

    torch.testing.assert_close(
        X.grad[:, 3:],
        torch.zeros_like(X.grad[:, 3:]),
        rtol=0,
        atol=1e-12
    )

def test_attention_gradcheck():

    torch.manual_seed(42)

    model = AttentionEngine(
        d_model=4,
        num_heads=2,
        use_rope=True,
        dropout=0.0
    ).double().eval()

    X = torch.randn(
        1, 3, 4,
        dtype=torch.float64,
        requires_grad=True
    )

    passed = torch.autograd.gradcheck(
        lambda x: model(
            x,
            backend="manual",
            causal=True
        ),
        (X,),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-3
    )

    assert passed    