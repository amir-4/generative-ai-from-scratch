import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from attention_engine.torch_engine import (
    AttentionEngine
)


def generate_batch(
    batch_size=64,
    memory_size=8,
    num_ids=16,
    num_values=16,
    generator=None
):

    if not 1 <= memory_size <= num_ids:
        raise ValueError("Invalid memory size")

    # Unique random IDs in each sequence
    ids = torch.rand(
        batch_size,
        num_ids,
        generator=generator
    ).argsort(dim=-1)[:, :memory_size]

    # Random values for memory entries
    values = torch.randint(
        0,
        num_values,
        (batch_size, memory_size),
        generator=generator
    )

    target_position = torch.randint(
        0,
        memory_size,
        (batch_size,),
        generator=generator
    )

    batch_indices = torch.arange(batch_size)

    target_ids = ids[
        batch_indices,
        target_position
    ]

    labels = values[
        batch_indices,
        target_position
    ]

    memory_id_features = F.one_hot(
        ids,
        num_classes=num_ids
    ).float()

    memory_value_features = F.one_hot(
        values,
        num_classes=num_values
    ).float()

    memory_type = torch.zeros(
        batch_size, memory_size, 1
    )

    memory = torch.cat([
        memory_id_features,
        memory_value_features,
        memory_type
    ], dim=-1)

    query_ids = F.one_hot(
        target_ids,
        num_classes=num_ids
    ).float().unsqueeze(1)

    query_values = torch.zeros(
        batch_size, 1, num_values
    )

    query_type = torch.ones(
        batch_size, 1, 1
    )

    query = torch.cat([
        query_ids,
        query_values,
        query_type
    ], dim=-1)

    X = torch.cat(
        [memory, query],
        dim=1
    )

    return X, labels, target_position


class AssociativeRecallModel(nn.Module):

    def __init__(
        self,
        num_ids=16,
        num_values=16,
        d_model=64,
        num_heads=4,
        use_rope=True
    ):

        super().__init__()

        input_dim = (
            num_ids + num_values + 1
        )

        self.input_projection = nn.Linear(
            input_dim,
            d_model
        )

        self.attention = AttentionEngine(
            d_model=d_model,
            num_heads=num_heads,
            use_rope=use_rope,
            dropout=0.0
        )

        self.classifier = nn.Linear(
            d_model,
            num_values
        )

    def forward(
        self,
        X,
        return_weights=False
    ):

        hidden = self.input_projection(X)

        if return_weights:

            output, weights = self.attention(
                hidden,
                causal=True,
                return_weights=True
            )

        else:

            output = self.attention(
                hidden,
                causal=True
            )

        # Classify the final query position
        query_output = output[:, -1, :]

        logits = self.classifier(
            query_output
        )

        if return_weights:
            return logits, weights

        return logits

def train_recall_model(
    model,
    steps=1500,
    batch_size=64,
    lr=0.003
):

    device = next(
        model.parameters()
    ).device

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr
    )

    generator = torch.Generator()
    generator.manual_seed(123)

    history = []

    model.train()

    for step in range(steps):

        X, labels, positions = generate_batch(
            batch_size=batch_size,
            generator=generator
        )

        X = X.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(
            set_to_none=True
        )

        logits = model(X)

        loss = F.cross_entropy(
            logits,
            labels
        )

        loss.backward()

        optimizer.step()

        accuracy = (
            logits.argmax(dim=-1)
            == labels
        ).float().mean().item()

        history.append({
            "step": step,
            "loss": loss.item(),
            "accuracy": accuracy
        })

        if step % 250 == 0:

            print(
                f"Step {step:04d} | "
                f"Loss {loss.item():.4f} | "
                f"Accuracy {accuracy:.2%}"
            )

    return history


torch.manual_seed(42)

model = AssociativeRecallModel(
    d_model=64,
    num_heads=4,
    use_rope=True
)

history = train_recall_model(
    model,
    steps=1500
)

def evaluate_recall(
    model,
    memory_size=8,
    batch_size=2000,
    seed=999
):

    generator = torch.Generator()
    generator.manual_seed(seed)

    device = next(
        model.parameters()
    ).device

    X, labels, positions = generate_batch(
        batch_size=batch_size,
        memory_size=memory_size,
        generator=generator
    )

    X = X.to(device)
    labels = labels.to(device)
    positions = positions.to(device)

    model.eval()

    with torch.no_grad():

        logits, weights = model(
            X,
            return_weights=True
        )

        predictions = logits.argmax(-1)

        accuracy = (
            predictions == labels
        ).float().mean().item()

        loss = F.cross_entropy(
            logits,
            labels
        ).item()

        # Attention from the final query
        query_weights = weights[:, :, -1, :]

        correct_weights = query_weights.gather(
            dim=-1,
            index=positions[
                :, None, None
            ].expand(
                -1,
                query_weights.shape[1],
                1
            )
        )

        mean_target_attention = (
            correct_weights.mean().item()
        )

        head_retrieval = (
            query_weights.argmax(dim=-1)
            == positions[:, None]
        ).float().mean(dim=0)

    return {
        "memory_size": memory_size,
        "loss": loss,
        "accuracy": accuracy,
        "mean_target_attention": mean_target_attention,
        "per_head_retrieval": (
            head_retrieval.cpu().tolist()
        )
    }

print(
    evaluate_recall(
        model,
        memory_size=8
    )
)

for memory_size in [2, 4, 8, 12, 16]:

    result = evaluate_recall(
        model,
        memory_size=memory_size
    )

    print(result)


import matplotlib.pyplot as plt

model.eval()

with torch.no_grad():

    X, labels, target_pos = generate_batch(
        batch_size=1,
        memory_size=8
    )

    device = next(
        model.parameters()
    ).device

    logits, weights = model(
        X.to(device),
        return_weights=True
    )

    attention_maps = (
        weights[0].cpu().numpy()
    )

    prediction = logits.argmax(
        dim=-1
    ).item()

print("Target:", labels.item())

print("Prediction:", prediction)

print(
    "Correct memory position:",
    target_pos.item()
)

for head in range(attention_maps.shape[0]):

    plt.figure(figsize=(6, 5))

    plt.imshow(
        attention_maps[head],
        cmap="Blues",
        vmin=0,
        vmax=1
    )

    plt.colorbar(
        label="Attention weight"
    )

    plt.xlabel("Key position")
    plt.ylabel("Query position")

    plt.title(
        f"Attention Head {head + 1}"
    )

    plt.scatter(
        target_pos.item(),
        attention_maps.shape[-2] - 1,
        marker="s",
        facecolors="none",
        edgecolors="red",
        s=180
    )

    plt.show()