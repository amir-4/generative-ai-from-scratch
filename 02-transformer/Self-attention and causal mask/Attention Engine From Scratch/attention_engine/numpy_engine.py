import math
import numpy as np


def apply_rope_numpy(x, positions, base=10000.0):
    """
    x: (B, H, T, Dh)
    positions: (T,)

    Uses adjacent-pair rotary convention:
    (x0, x1), (x2, x3), ...
    """

    head_dim = x.shape[-1]

    if head_dim % 2 != 0:
        raise ValueError(
            "RoPE requires an even head dimension"
        )

    if len(positions) != x.shape[-2]:
        raise ValueError("Invalid position count")

    # Frequencies: (Dh / 2,)
    inv_freq = base ** (
        -np.arange(0, head_dim, 2) / head_dim
    )

    # Angles: (T, Dh / 2)
    angles = np.outer(
        positions,
        inv_freq
    )

    # Broadcast across batch and heads
    cos = np.cos(angles)[None, None, :, :]
    sin = np.sin(angles)[None, None, :, :]

    # Split adjacent coordinate pairs
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]

    # Rotate each pair
    rotated_even = (
        x_even * cos - x_odd * sin
    )

    rotated_odd = (
        x_even * sin + x_odd * cos
    )

    output = np.empty_like(x)

    output[..., 0::2] = rotated_even
    output[..., 1::2] = rotated_odd

    return output




# Build The Mask 

def build_mask_numpy(positions, batch_size, causal=True, valid_tokens=None):
    T = len(positions)
    allowed = np.ones((batch_size, 1, T, T), dtype=bool)

    if causal:
        causal_mask = positions[:, None] >= positions[None, :]
        allowed &= causal_mask[None, None, :, :]

    if valid_tokens is not None:
        valid_tokens = np.asarray(valid_tokens, dtype=bool)

        if valid_tokens.shape != (batch_size, T):
            raise ValueError("valid_tokens must have shape (B, T)")

        allowed &= valid_tokens[:, None, None, :]

    return allowed 



# Build Masked Softmax
def masked_softmax_numpy(scores, allowed):

    masked = np.where( allowed, scores, -np.inf)

    row_max = np.max(masked, axis=-1, keepdims=True)

    # Safe handling of fully masked rows
    row_max = np.where(np.isfinite(row_max), row_max, 0.0)

    exponentials = np.exp( masked - row_max)

    denominator = exponentials.sum(axis=-1, keepdims=True)

    return np.divide(exponentials, denominator,out=np.zeros_like(exponentials), where=denominator > 0)




# Concate the whole Attention Engine

class NumPyAttentionEngine:

    def __init__(self, d_model, num_heads, use_rope=True, rope_base=10000.0, seed=42):

        if d_model <= 0 or num_heads <= 0:
            raise ValueError("Dimensions must be positive")

        if d_model % num_heads != 0:
            raise ValueError(
                "d_model must be divisible by num_heads"
            )

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.use_rope = use_rope
        self.rope_base = rope_base

        if use_rope and self.head_dim % 2 != 0:
            raise ValueError(
                "RoPE requires an even head dimension"
            )

        self.scale = 1 / math.sqrt(self.head_dim)

        rng = np.random.default_rng(seed)

        std = 1 / math.sqrt(d_model)

        self.W_Q = rng.normal(0, std, (d_model, d_model))

        self.W_K = rng.normal(0, std, (d_model, d_model))

        self.W_V = rng.normal(0, std, (d_model, d_model))

        self.W_O = rng.normal(0, std, (d_model, d_model))

    def split_heads(self, x):

        B, T, D = x.shape

        x = x.reshape(B, T, self.num_heads, self.head_dim)

        return x.transpose(0, 2, 1, 3)

    def merge_heads(self, x):

        B, H, T, Dh = x.shape

        return x.transpose( 0, 2, 1, 3).reshape(B, T, self.d_model)

    def forward(self, x, causal=True, valid_tokens=None, positions=None):

        x = np.asarray(x)

        B, T, D = x.shape

        if D != self.d_model or T == 0:
            raise ValueError("Invalid input shape")

        if positions is None:
            positions = np.arange(T)

        positions = np.asarray(positions)

        if (
            positions.shape != (T,)
            or not np.all(np.diff(positions) > 0)
        ):
            raise ValueError(
                "Positions must be strictly increasing"
            )

        # 1. Linear projections
        Q = x @ self.W_Q
        K = x @ self.W_K
        V = x @ self.W_V

        # 2. Split heads
        Q = self.split_heads(Q)
        K = self.split_heads(K)
        V = self.split_heads(V)

        # 3. Apply positional rotations
        if self.use_rope:

            Q = apply_rope_numpy(Q, positions, self.rope_base)

            K = apply_rope_numpy(K, positions, self.rope_base)

        # 4. Scaled dot-product
        scores = (Q @ K.swapaxes(-2, -1)) * self.scale

        # 5. Build attention mask
        allowed = build_mask_numpy(positions, B, causal, valid_tokens)

        # 6. Masked softmax
        weights = masked_softmax_numpy(scores, allowed)

        # 7. Value aggregation
        head_outputs = weights @ V

        # 8. Merge heads
        merged = self.merge_heads(head_outputs)

        # 9. Output projection
        output = merged @ self.W_O

        return output, weights

    def count_parameters(self):

        return (self.W_Q.size + self.W_K.size + self.W_V.size + self.W_O.size)