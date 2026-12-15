# Problem 3 (OPTIONAL): edit or extend this configuration.
# Keep block_size=128, vocab_size=512 and at most 5M parameters.
from dataclasses import dataclass

NORMS = ("post", "pre")
POS_ENCODINGS = ("learned", "rope")
MLPS = ("gelu", "swiglu")


@dataclass
class GPTConfig:
    vocab_size: int = 512
    block_size: int = 128
    n_layer: int = 6
    n_head: int = 8
    n_embd: int = 256
    dropout: float = 0.0
    # "post": Add & Norm as in the lecture (baseline); "pre": GPT-2 style Pre-LN.
    norm: str = "post"
    # "learned": absolute position table (baseline); "rope": rotary embeddings in attention.
    pos_encoding: str = "rope"
    rope_base: float = 10000.0
    # "gelu": two-layer GELU MLP (baseline); "swiglu": gated MLP.
    mlp: str = "gelu"
    # SwiGLU hidden size; 0 picks about 8/3 * n_embd to match the GELU MLP size.
    mlp_hidden: int = 0

    def __post_init__(self):
        if min(self.block_size, self.n_layer, self.n_head, self.n_embd) < 1 or self.n_embd % self.n_head:
            raise ValueError("Invalid model dimensions.")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1).")
        if self.norm not in NORMS:
            raise ValueError(f"norm must be one of {NORMS}.")
        if self.pos_encoding not in POS_ENCODINGS:
            raise ValueError(f"pos_encoding must be one of {POS_ENCODINGS}.")
        if self.mlp not in MLPS or self.mlp_hidden < 0:
            raise ValueError(f"mlp must be one of {MLPS} with mlp_hidden >= 0.")
