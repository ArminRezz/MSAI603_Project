"""Device, and the string encoded for one Native step: agent | kind | etext.

s05_sentence_vectors.py and Who&When both use this string.
"""


def pick_device():
    import torch
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def embed_text(steps):
    """agent | kind | short step text."""
    return (steps.agent + " | " + steps.kind + " | " + steps.etext).tolist()
