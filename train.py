import json
import math
import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F


DATA_PATH = "data.txt"
MODEL_PATH = "lyzy_model.pth"
VOCAB_PATH = "lyzy_vocab.json"

BATCH_SIZE = 32
BLOCK_SIZE = 128
EMBED_DIM = 160
NUM_HEADS = 4
NUM_LAYERS = 4
DROPOUT = 0.12

LEARNING_RATE = 3e-3
MAX_STEPS = 1400
EVAL_INTERVAL = 200
SEED = 42


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_corpus(path: str) -> str:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing dataset file: {path}")
    with open(path, "r", encoding="utf-8") as f:
        text = f.read().replace("\r\n", "\n").strip()
    if len(text) < BLOCK_SIZE + 2:
        raise ValueError("data.txt is too short for BLOCK_SIZE. Add more lines.")
    return text


def build_vocab(text: str) -> tuple[dict[str, int], dict[int, str]]:
    chars = sorted(list(set(text)))
    stoi = {ch: idx for idx, ch in enumerate(chars)}
    itos = {idx: ch for idx, ch in enumerate(chars)}
    return stoi, itos


def encode(text: str, stoi: dict[str, int]) -> list[int]:
    return [stoi[ch] for ch in text if ch in stoi]


def get_batch(
    data: torch.Tensor, batch_size: int, block_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = len(data) - block_size - 1
    ix = torch.randint(0, max_start + 1, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


class CausalSelfAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, block_size: int, dropout: float):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        mask = torch.tril(torch.ones(block_size, block_size, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, block_size, block_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, embed_dim = x.shape
        q, k, v = self.qkv_proj(x).chunk(3, dim=-1)

        q = q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) * self.scale
        scores = scores.masked_fill(~self.causal_mask[:, :, :seq_len, :seq_len], float("-inf"))
        weights = self.attn_dropout(F.softmax(scores, dim=-1))

        out = (weights @ v).transpose(1, 2).contiguous().view(bsz, seq_len, embed_dim)
        return self.resid_dropout(self.out_proj(out))


class FeedForward(nn.Module):
    def __init__(self, embed_dim: int, dropout: float):
        super().__init__()
        hidden_dim = 4 * embed_dim
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, block_size: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.attn = CausalSelfAttention(embed_dim, num_heads, block_size, dropout)
        self.ln2 = nn.LayerNorm(embed_dim)
        self.ffn = FeedForward(embed_dim, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class LyzyNet(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = EMBED_DIM,
        num_heads: int = NUM_HEADS,
        num_layers: int = NUM_LAYERS,
        block_size: int = BLOCK_SIZE,
        dropout: float = DROPOUT,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.block_size = block_size
        self.dropout = dropout

        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.position_embedding = nn.Embedding(block_size, embed_dim)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(embed_dim, num_heads, block_size, dropout) for _ in range(num_layers)]
        )
        self.ln_final = nn.LayerNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, seq_len = idx.shape
        if seq_len > self.block_size:
            raise ValueError(f"Sequence length {seq_len} exceeds block_size {self.block_size}")

        positions = torch.arange(0, seq_len, device=idx.device).unsqueeze(0)
        x = self.drop(self.token_embedding(idx) + self.position_embedding(positions))

        for block in self.blocks:
            x = block(x)

        logits = self.lm_head(self.ln_final(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, self.vocab_size), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 180,
        temperature: float = 0.75,
        top_k: int | None = 20,
        stop_token_ids: set[int] | None = None,
    ) -> torch.Tensor:
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size :]
            logits, _ = self(idx_cond)
            next_logits = logits[:, -1, :]

            if temperature <= 0:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                scaled = next_logits / temperature
                if top_k is not None and top_k > 0:
                    k = min(top_k, scaled.size(-1))
                    top_vals, _ = torch.topk(scaled, k, dim=-1)
                    cutoff = top_vals[:, -1].unsqueeze(-1)
                    scaled = torch.where(
                        scaled < cutoff,
                        torch.full_like(scaled, float("-inf")),
                        scaled,
                    )
                probs = F.softmax(scaled, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            idx = torch.cat((idx, next_token), dim=1)
            if stop_token_ids and next_token.item() in stop_token_ids:
                break
        return idx


def train() -> None:
    set_seed(SEED)
    device = get_device()
    print(f"Training Lyzy AI on device: {device}")

    text = load_corpus(DATA_PATH)
    stoi, itos = build_vocab(text)
    vocab_size = len(stoi)
    print(f"Corpus size: {len(text):,} chars | Vocab size: {vocab_size}")

    encoded = torch.tensor(encode(text, stoi), dtype=torch.long)
    split_idx = max(1, int(0.9 * len(encoded)))
    train_data = encoded[:split_idx]
    val_data = encoded[split_idx:] if split_idx < len(encoded) - BLOCK_SIZE - 2 else encoded

    model = LyzyNet(
        vocab_size=vocab_size,
        embed_dim=EMBED_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        block_size=BLOCK_SIZE,
        dropout=DROPOUT,
    ).to(device)

    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {param_count:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_STEPS, eta_min=1e-4)

    start_time = time.time()
    model.train()

    for step in range(1, MAX_STEPS + 1):
        xb, yb = get_batch(train_data, BATCH_SIZE, BLOCK_SIZE, device)
        _, loss = model(xb, yb)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        if step == 1 or step % EVAL_INTERVAL == 0 or step == MAX_STEPS:
            model.eval()
            with torch.no_grad():
                val_losses = []
                for _ in range(8):
                    vx, vy = get_batch(val_data, min(BATCH_SIZE, 16), BLOCK_SIZE, device)
                    _, v_loss = model(vx, vy)
                    val_losses.append(v_loss.item())
                avg_val_loss = sum(val_losses) / len(val_losses)

            elapsed = time.time() - start_time
            print(
                f"Step {step:4d}/{MAX_STEPS} | "
                f"Train Loss: {loss.item():.4f} | "
                f"Val Loss: {avg_val_loss:.4f} | "
                f"Elapsed: {elapsed:.1f}s"
            )
            model.train()

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {
                "vocab_size": vocab_size,
                "embed_dim": EMBED_DIM,
                "num_heads": NUM_HEADS,
                "num_layers": NUM_LAYERS,
                "block_size": BLOCK_SIZE,
                "dropout": DROPOUT,
            },
        },
        MODEL_PATH,
    )

    with open(VOCAB_PATH, "w", encoding="utf-8") as f:
        json.dump({"stoi": stoi, "itos": {str(k): v for k, v in itos.items()}}, f, indent=2)

    print(f"Saved Lyzy AI weights to '{MODEL_PATH}' and vocabulary to '{VOCAB_PATH}'.")


if __name__ == "__main__":
    train()
