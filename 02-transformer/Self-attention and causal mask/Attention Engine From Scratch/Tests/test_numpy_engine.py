import numpy as np

from attention_engine.numpy_engine import (
    apply_rope_numpy,
    masked_softmax_numpy,
    NumPyAttentionEngine
)


# Check that the state Zero do not change the vector
def test_rope_position_zero():

    rng = np.random.default_rng(42)

    X = rng.normal(size=(2, 4, 1, 8))

    output = apply_rope_numpy(
        X,
        np.array([0])
    )

    np.testing.assert_allclose(
        output,
        X,
        atol=1e-12
    )


# Check that the Vector Length do not change

def test_rope_norm_preservation():

    rng = np.random.default_rng(42)

    X = rng.normal(size=(2, 4, 16, 8))

    rotated = apply_rope_numpy(
        X,
        np.arange(16)
    )

    original_norms = np.linalg.norm(
        X,
        axis=-1
    )

    rotated_norms = np.linalg.norm(
        rotated,
        axis=-1
    )

    np.testing.assert_allclose(
        original_norms,
        rotated_norms,
        rtol=1e-10,
        atol=1e-12
    )


# Check if the score still the same when change the both locations

def test_rope_relative_position():

    rng = np.random.default_rng(42)

    Q = rng.normal(size=(1, 2, 1, 8))
    K = rng.normal(size=(1, 2, 1, 8))

    q1 = apply_rope_numpy(
        Q, np.array([3])
    )

    k1 = apply_rope_numpy(
        K, np.array([8])
    )

    q2 = apply_rope_numpy(
        Q, np.array([103])
    )

    k2 = apply_rope_numpy(
        K, np.array([108])
    )

    score1 = q1 @ k1.swapaxes(-2, -1)

    score2 = q2 @ k2.swapaxes(-2, -1)

    np.testing.assert_allclose(
        score1,
        score2,
        atol=1e-10,
        rtol=1e-10
    )


## Check the mask

def test_fully_masked_rows():

    scores = np.array([
        [2.0, 1.0, 3.0],
        [1.0, 2.0, 3.0]
    ])

    allowed = np.array([
        [True, True, False],
        [False, False, False]
    ])

    weights = masked_softmax_numpy(
        scores,
        allowed
    )

    assert np.isfinite(weights).all()

    np.testing.assert_allclose(
        weights[0].sum(),
        1.0
    )

    np.testing.assert_array_equal(
        weights[1],
        np.zeros(3)
    )


# Check the the large logits
def test_large_logits():

    scores = np.array([
        [10000.0, 9999.0, -10000.0]
    ])

    allowed = np.ones_like(
        scores,
        dtype=bool
    )

    weights = masked_softmax_numpy(
        scores,
        allowed
    )

    assert np.isfinite(weights).all()

    np.testing.assert_allclose(
        weights.sum(axis=-1),
        1.0
    )

def test_numpy_causal_prefix():

    rng = np.random.default_rng(42)

    model = NumPyAttentionEngine(
        d_model=32,
        num_heads=4,
        use_rope=True
    )

    X = rng.normal(size=(2, 8, 32))

    original, weights = model.forward(X)

    changed = X.copy()

    changed[:, 4:, :] = rng.normal(
        size=(2, 4, 32)
    ) * 100

    modified, _ = model.forward(changed)

    np.testing.assert_allclose(
        original[:, :4],
        modified[:, :4],
        rtol=1e-10,
        atol=1e-10
    )

    assert np.count_nonzero(
        np.triu(weights, k=1)
    ) == 0