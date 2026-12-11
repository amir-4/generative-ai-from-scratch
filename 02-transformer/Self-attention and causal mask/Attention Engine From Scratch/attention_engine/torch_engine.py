import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RotaryEmbedding(nn.Module):

    def __init__(self, head_dim, base=10000.0):

        super().__init__()

        if head_dim % 2 != 0:
            raise ValueError(
                "RoPE requires an even head dimension"
            )

        self.head_dim = head_dim
        self.base = base

    def forward(self, x, positions):

        # Keep angle computation in at least FP32
        compute_dtype = (
            torch.float64
            if x.dtype == torch.float64
            else torch.float32
        )

        indices = torch.arange(0, self.head_dim, 2, device=x.device, dtype=compute_dtype)

        inv_freq = self.base ** ( -indices / self.head_dim)

        angles = torch.outer( positions.to(compute_dtype), inv_freq)

        cos = angles.cos()[None, None, :, :]
        sin = angles.sin()[None, None, :, :]

        x_float = x.to(compute_dtype)

        x_even = x_float[..., 0::2]
        x_odd = x_float[..., 1::2]

        rotated_even = (
            x_even * cos - x_odd * sin
        )

        rotated_odd = (
            x_even * sin + x_odd * cos
        )

        rotated = torch.stack(
            [rotated_even, rotated_odd],
            dim=-1
        )

        rotated = rotated.flatten(-2)

        return rotated.to(x.dtype)



# Build mask Function by torch

def build_mask_torch(
    positions,
    batch_size,
    causal=True,
    valid_tokens=None
):

    T = positions.numel()

    allowed = torch.ones(
        batch_size, 1, T, T,
        device=positions.device,
        dtype=torch.bool
    )

    if causal:

        causal_mask = (
            positions[:, None]
            >= positions[None, :]
        )

        allowed = (
            allowed
            & causal_mask[None, None, :, :]
        )

    if valid_tokens is not None:

        valid_tokens = valid_tokens.to(
            device=positions.device,
            dtype=torch.bool
        )

        if valid_tokens.shape != (batch_size, T):
            raise ValueError(
                "valid_tokens must have shape (B, T)"
            )

        allowed = (
            allowed
            & valid_tokens[:, None, None, :]
        )

    return allowed


def masked_softmax_torch(scores, allowed):

    has_valid_key = allowed.any(
        dim=-1,
        keepdim=True
    )

    masked_scores = scores.masked_fill(
        ~allowed,
        float("-inf")
    )

    # Prevent softmax over entirely masked rows
    safe_scores = torch.where(
        has_valid_key,
        masked_scores,
        torch.zeros_like(masked_scores)
    )

    compute_dtype = (
        torch.float32
        if scores.dtype in (
            torch.float16,
            torch.bfloat16
        )
        else scores.dtype
    )

    weights = torch.softmax(
        safe_scores,
        dim=-1,
        dtype=compute_dtype
    )

    weights = weights.masked_fill(
        ~allowed,
        0.0
    )

    return weights.to(scores.dtype)


#Build the whole Attention

class AttentionEngine(nn.Module):

    def __init__(
        self,
        d_model,
        num_heads,
        dropout=0.0,
        use_rope=True,
        rope_base=10000.0
    ):

        super().__init__()

        if d_model <= 0 or num_heads <= 0:
            raise ValueError(
                "Dimensions must be positive"
            )

        if d_model % num_heads != 0:
            raise ValueError(
                "d_model must be divisible by num_heads"
            )

        if not 0 <= dropout < 1:
            raise ValueError("Invalid dropout")

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.scale = 1 / math.sqrt(
            self.head_dim
        )

        self.dropout = dropout

        # Fused query, key and value projections
        self.qkv = nn.Linear(
            d_model,
            3 * d_model,
            bias=False
        )

        self.output_projection = nn.Linear(
            d_model,
            d_model,
            bias=False
        )

        self.rope = (
            RotaryEmbedding(
                self.head_dim,
                base=rope_base
            )
            if use_rope
            else None
        )

    def split_heads(self, x):

        B, T, D = x.shape

        return x.reshape(
            B,
            T,
            self.num_heads,
            self.head_dim
        ).transpose(1, 2)

    def merge_heads(self, x):

        B, H, T, Dh = x.shape

        return x.transpose(
            1, 2
        ).reshape(B, T, self.d_model)

    def project(self, x, positions):

        Q, K, V = self.qkv(x).chunk(
            3,
            dim=-1
        )

        Q = self.split_heads(Q)
        K = self.split_heads(K)
        V = self.split_heads(V)

        if self.rope is not None:

            Q = self.rope(Q, positions)
            K = self.rope(K, positions)

        return Q, K, V

    def manual_attention(
        self,
        Q, K, V,
        allowed
    ):

        scores = (
            (Q * self.scale)
            @ K.transpose(-2, -1)
        )

        weights = masked_softmax_torch(
            scores,
            allowed
        )

        dropped_weights = F.dropout(
            weights,
            p=self.dropout,
            training=self.training
        )

        output = dropped_weights @ V

        return output, weights

    def forward(
        self,
        x,
        causal=True,
        valid_tokens=None,
        positions=None,
        backend="manual",
        return_weights=False
    ):

        if x.ndim != 3:
            raise ValueError("Expected (B, T, D)")

        B, T, D = x.shape

        if D != self.d_model or T == 0:
            raise ValueError("Invalid input shape")

        if positions is None:

            positions = torch.arange(
                T,
                device=x.device
            )

        else:

            positions = positions.to(
                device=x.device
            )

            if (
                positions.shape != (T,)
                or not torch.all(
                    positions[1:] > positions[:-1]
                ).item()
            ):
                raise ValueError(
                    "Positions must be strictly increasing"
                )

        Q, K, V = self.project(
            x,
            positions
        )

        weights = None

        if backend == "manual":

            allowed = build_mask_torch(
                positions,
                B,
                causal,
                valid_tokens
            )

            heads, weights = self.manual_attention(
                Q, K, V, allowed
            )

        elif backend == "sdpa":

            if return_weights:
                raise ValueError(
                    "Use manual backend to inspect weights"
                )

            dropout_p = (
                self.dropout
                if self.training
                else 0.0
            )

            if valid_tokens is None:

                # Avoid materializing an explicit dense mask
                heads = F.scaled_dot_product_attention(
                    Q, K, V,
                    dropout_p=dropout_p,
                    is_causal=causal
                )

            else:

                allowed = build_mask_torch(
                    positions,
                    B,
                    causal,
                    valid_tokens
                )

                has_valid_key = allowed.any(
                    dim=-1,
                    keepdim=True
                )

                # Give empty rows one temporary valid key
                first_key = (
                    torch.arange(
                        T,
                        device=x.device
                    ) == 0
                ).view(1, 1, 1, T)

                safe_allowed = (
                    allowed
                    | (~has_valid_key & first_key)
                )

                heads = F.scaled_dot_product_attention(
                    Q, K, V,
                    attn_mask=safe_allowed,
                    is_causal=False,
                    dropout_p=dropout_p
                )

                # Restore zero output for empty rows
                heads = heads.masked_fill(
                    ~has_valid_key,
                    0.0
                )

        else:

            raise ValueError("Unknown backend")

        merged = self.merge_heads(heads)

        output = self.output_projection(
            merged
        )

        if return_weights:
            return output, weights

        return output    


torch.manual_seed(42)

engine = AttentionEngine(
    d_model=128,
    num_heads=8,
    use_rope=True,
    dropout=0.0
)

X = torch.randn(
    2, 16, 128
)

output, weights = engine(
    X,
    causal=True,
    backend="manual",
    return_weights=True
)

print("Input:", X.shape)

print("Output:", output.shape)

print("Weights:", weights.shape)

print(
    "Parameters:",
    sum(
        p.numel()
        for p in engine.parameters()
    )
)


engine.eval()

with torch.no_grad():

    fast_output = engine(
        X,
        causal=True,
        backend="sdpa"
    )

    manual_output = engine(
        X,
        causal=True,
        backend="manual"
    )

torch.testing.assert_close(
    fast_output,
    manual_output,
    rtol=1e-4,
    atol=1e-5
)