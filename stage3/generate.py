"""The generation loop without a KV cache: every step runs the model on the whole sequence."""
import torch

PROMPTS = ["The capital of France is",
           "In a shocking finding, scientists discovered a herd of unicorns living in",
           "def fibonacci(n):\n    "]


@torch.inference_mode()
def generate(model, ids, n, pick=lambda logits: logits.argmax(-1, keepdim=True)):
    """ids: (B, T). pick maps last-position logits (B, V) to next ids (B, 1); default greedy."""
    for _ in range(n):
        logits = model(ids, last_only=True)[:, -1]   # recompute all T positions; logits for the last only
        ids = torch.cat([ids, pick(logits)], dim=1)
    return ids


def greedy(model, ids, n):
    return generate(model, ids, n)
