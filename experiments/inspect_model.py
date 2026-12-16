"""Capture actual tensor shapes, gradients, train-only lengths and reader activations."""

import json
import math
import statistics
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from .data import ROOT, load_data
from src.rag.generation import BartGenerator
from src.rag.training import rag_sequence_loss
from src.rag.natural_questions import write_json


def main():
    device = torch.device("cuda")
    rows, r = load_data("nq", device)
    g = BartGenerator(device)
    state = torch.load(
        ROOT / "nq/fit/weights.pt", map_location="cpu", weights_only=True
    )
    g.model.load_state_dict(state["bart"])
    r.question_encoder.encoder.load_state_dict(state["query"])
    train_ids = set(state["config"]["train_ids"])
    del state
    training = [x for x in rows["train"] if x["id"] in train_ids]
    lengths = [len(g.tokenizer.encode(x["question"])) for x in training]
    example = training[0]
    shapes = {}
    activations = []
    hooks = []

    def record(name, width):
        def hook(module, args, result):
            hidden = result[0] if isinstance(result, tuple) else result
            assert hidden.ndim == 3 and hidden.shape[-1] == width
            shapes[name] = dict(shape=list(hidden.shape), dtype=str(hidden.dtype))
            if name.startswith("encoder"):
                activations.append(hidden[0].detach().float().norm(dim=-1).cpu())

        return hook

    stacks = (
        ("encoder", g.model.model.encoder.layers, 1024),
        ("decoder", g.model.model.decoder.layers, 1024),
        (
            "query",
            r.question_encoder.encoder.question_encoder.bert_model.encoder.layer,
            768,
        ),
    )
    for prefix, layers, width in stacks:
        for i, layer in enumerate(layers):
            hooks.append(layer.register_forward_hook(record(f"{prefix}.{i}", width)))
    for model in (g.model, r.question_encoder.encoder):
        model.train().requires_grad_(True)
    torch.manual_seed(42)
    loss = rag_sequence_loss(example["question"], example["answers"][0], r, g, 5)
    loss.backward()
    gradients = {}
    for prefix, layers, _ in stacks:
        for i, layer in enumerate(layers):
            gradients[f"{prefix}.{i}"] = math.sqrt(
                sum(
                    p.grad.float().norm().item() ** 2
                    for p in layer.parameters()
                    if p.grad is not None
                )
            )
    for hook in hooks:
        hook.remove()
    block = g.model.model.encoder.layers[0]
    d, f = 1024, 4096
    hand = 4 * (d * d + d) + 2 * d * f + f + d + 4 * d
    assert hand == sum(p.numel() for p in block.parameters())
    write_json(
        ROOT / "internals.json",
        dict(
            question=example,
            shapes=shapes,
            gradient_norms=gradients,
            encoder_block_params=hand,
            train_question_length_mean=statistics.mean(lengths),
            train_question_length_sd=statistics.pstdev(lengths),
            train_question_count=len(training),
        ),
    )
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.imshow(torch.stack(activations)[:, :100], aspect="auto")
    ax.set(
        xlabel="Encoder input token position",
        ylabel="BART encoder layer",
        title=example["question"] + "\nAccepted answer: " + example["answers"][0],
    )
    fig.tight_layout()
    fig.savefig(ROOT / "internals.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ds, ax in zip(("nq", "squad"), axes):
        curve = json.loads((ROOT / ds / "fit/curve.json").read_text())
        ax.plot(
            [p["offset"] for p in curve],
            [p["training_nll"] for p in curve],
            alpha=0.5,
            label="Training",
        )
        val = [p for p in curve if "validation_nll" in p]
        ax.plot(
            [p["offset"] for p in val],
            [p["validation_nll"] for p in val],
            label="Validation",
        )
        ax.set(title=ds, xlabel="Training examples", ylabel="Sequence NLL")
        ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "curves.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
