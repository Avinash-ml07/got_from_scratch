"""
================================================================================
  GPT FROM SCRATCH — Character-Level Decoder-Only Transformer
  Based on Andrej Karpathy's "Let's build GPT: from scratch, in code, spelled out."
  Extended with: Q&A / interactive chatbot terminal loop.

  Usage:
    1. Place your training text in a file called `input.txt` (same directory).
    2. Run:  python gpt_from_scratch.py
    3. After training, type any prompt at the "You:" terminal prompt.
       Press Enter twice (empty line) to exit.

  Tensor dimension comments use the shorthand:
    B  = batch_size  (number of independent sequences processed in parallel)
    T  = block_size  (sequence / time dimension — number of tokens)
    C  = n_embd      (embedding / channel dimension)
================================================================================
"""

import os
import math
import torch
import torch.nn as nn
from torch.nn import functional as F

# ==============================================================================
# 1. HYPERPARAMETERS
# ==============================================================================

# ── Data & training ──────────────────────────────────────────────────────────
batch_size    = 32       # how many independent sequences are processed in parallel
block_size    = 128      # maximum context length (tokens) the model sees at once
max_iters     = 5000     # total gradient update steps
eval_interval = 500      # how often we print train/val loss
eval_iters    = 200      # number of batches averaged when estimating loss
learning_rate = 3e-4     # AdamW learning rate

# ── Model architecture ───────────────────────────────────────────────────────
n_embd   = 192   # embedding dimension  (C)
n_head   = 6     # number of attention heads  (each head_size = n_embd // n_head = 32)
n_layer  = 4     # number of Transformer blocks stacked
dropout  = 0.1   # dropout probability (set 0 to disable)

# ==============================================================================
# 2. DEVICE SELECTION
# ==============================================================================

device = (
    "cuda"  if torch.cuda.is_available()  else
    "mps"   if torch.backends.mps.is_available() else   # Apple Silicon
    "cpu"
)
print(f"[INFO] Using device: {device}")

# ==============================================================================
# 3. DATA LOADING & TOKENISATION  (character-level)
# ==============================================================================

DATA_FILE = "input.txt"

if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(
        f"'{DATA_FILE}' not found.  Place your training text next to this script."
    )

with open(DATA_FILE, "r", encoding="utf-8") as f:
    text = f.read()

# Build vocabulary from every unique character in the corpus
chars = sorted(set(text))
vocab_size = len(chars)
print(f"[INFO] Corpus length : {len(text):,} characters")
print(f"[INFO] Vocabulary    : {vocab_size} unique chars → {chars[:20]} …")

# Character ↔ integer mappings
stoi = {ch: i for i, ch in enumerate(chars)}   # string-to-index
itos = {i: ch for i, ch in enumerate(chars)}   # index-to-string

def encode(s: str) -> list[int]:
    """Convert a string to a list of integer token ids."""
    return [stoi[c] for c in s]

def decode(ids: list[int]) -> str:
    """Convert a list of token ids back to a string."""
    return "".join(itos[i] for i in ids)

# Train / validation split  (90 / 10)
data = torch.tensor(encode(text), dtype=torch.long)
n    = int(0.9 * len(data))
train_data = data[:n]
val_data   = data[n:]
print(f"[INFO] Train tokens  : {len(train_data):,}  |  Val tokens: {len(val_data):,}")

# ==============================================================================
# 4. BATCH SAMPLER
# ==============================================================================

def get_batch(split: str):
    """
    Sample a random mini-batch of (inputs, targets) from train or val data.

    Returns
    -------
    x : LongTensor  [B, T]   — input token ids
    y : LongTensor  [B, T]   — target token ids (x shifted right by 1)
    """
    source = train_data if split == "train" else val_data
    # Random start indices — ensure each sequence fits within the source
    ix = torch.randint(len(source) - block_size, (batch_size,))
    x  = torch.stack([source[i : i + block_size]     for i in ix])   # [B, T]
    y  = torch.stack([source[i + 1 : i + block_size + 1] for i in ix])  # [B, T]
    return x.to(device), y.to(device)

# ==============================================================================
# 5. LOSS ESTIMATOR  (no-grad, averaged over eval_iters batches)
# ==============================================================================

@torch.no_grad()
def estimate_loss(model: nn.Module) -> dict[str, float]:
    """Return mean cross-entropy loss on train and val splits."""
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out

# ==============================================================================
# 6. MODEL COMPONENTS
# ==============================================================================

# ── 6a. Single-Head Causal Self-Attention ────────────────────────────────────

class Head(nn.Module):
    """
    One head of causal (masked) self-attention.

    The key insight: each token can only attend to *past* tokens (and itself),
    enforced by a lower-triangular mask that zeroes future positions before
    the softmax.  This preserves the autoregressive property.
    """

    def __init__(self, head_size: int):
        super().__init__()
        # Linear projections — no bias, as is common in transformers
        self.key   = nn.Linear(n_embd, head_size, bias=False)  # (C → head_size)
        self.query = nn.Linear(n_embd, head_size, bias=False)  # (C → head_size)
        self.value = nn.Linear(n_embd, head_size, bias=False)  # (C → head_size)

        # Causal mask: lower-triangular matrix of ones, shape [T, T]
        # Registered as a buffer so it's not a learnable parameter but
        # still moves to the correct device with .to(device).
        self.register_buffer(
            "tril", torch.tril(torch.ones(block_size, block_size))
        )

        self.dropout = nn.Dropout(dropout)
        self.head_size = head_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : [B, T, C]
        returns : [B, T, head_size]
        """
        B, T, C = x.shape  # (batch, time/seq-len, channels/embd)

        k = self.key(x)    # [B, T, head_size]
        q = self.query(x)  # [B, T, head_size]

        # ── Scaled dot-product attention scores ──────────────────────────────
        # Q @ K^T  →  [B, T, head_size] @ [B, head_size, T]  =  [B, T, T]
        # We scale by 1/√head_size so the dot products don't grow too large,
        # which would push softmax into saturation (vanishing gradients).
        scale = self.head_size ** -0.5
        wei = q @ k.transpose(-2, -1) * scale   # [B, T, T]  (raw attention logits)

        # ── Causal mask: mask out future positions with -inf ─────────────────
        # self.tril[:T, :T] handles variable-length sequences ≤ block_size
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))  # [B, T, T]

        # Softmax over the last dimension (which token to attend to)
        wei = F.softmax(wei, dim=-1)  # [B, T, T]  (attention weights, sum-to-1)
        wei = self.dropout(wei)

        # ── Weighted aggregation of values ───────────────────────────────────
        v   = self.value(x)          # [B, T, head_size]
        out = wei @ v                # [B, T, T] @ [B, T, head_size] = [B, T, head_size]
        return out                   # [B, T, head_size]


# ── 6b. Multi-Head Self-Attention ────────────────────────────────────────────

class MultiHeadAttention(nn.Module):
    """
    Run `n_head` independent attention heads in parallel, then concatenate
    their outputs and project back to the model dimension C.

    Concatenating heads lets the model jointly attend to information from
    different representation subspaces (positions, content, syntax, …).
    """

    def __init__(self, num_heads: int, head_size: int):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        # Projection: concat of heads  [B, T, C]  →  [B, T, C]
        self.proj    = nn.Linear(num_heads * head_size, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x   : [B, T, C]
        out : [B, T, C]
        """
        # Each head: [B, T, C] → [B, T, head_size]
        # After cat along last dim: [B, T, n_head * head_size] == [B, T, C]
        out = torch.cat([h(x) for h in self.heads], dim=-1)  # [B, T, C]
        out = self.dropout(self.proj(out))                    # [B, T, C]
        return out


# ── 6c. Feed-Forward / MLP Block ─────────────────────────────────────────────

class FeedForward(nn.Module):
    """
    A simple position-wise MLP applied independently to each token.

    Architecture: Linear → GeLU → Linear → Dropout
    The inner dimension is expanded by 4× (standard Transformer convention).
    GeLU is smoother than ReLU and empirically works better for language models.
    """

    def __init__(self, n_embd: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),   # [B, T, C] → [B, T, 4C]
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),   # [B, T, 4C] → [B, T, C]
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x : [B, T, C]  →  [B, T, C]"""
        return self.net(x)


# ── 6d. Transformer Block ────────────────────────────────────────────────────

class Block(nn.Module):
    """
    One Transformer decoder block:
        Pre-LN Self-Attention  +  residual connection
        Pre-LN Feed-Forward    +  residual connection

    Pre-LN (LayerNorm *before* the sub-layer) is more stable to train than
    the original Post-LN formulation from "Attention Is All You Need".

    Residual / skip connections allow gradients to flow directly back to
    earlier layers, enabling much deeper networks.
    """

    def __init__(self, n_embd: int, n_head: int):
        super().__init__()
        head_size = n_embd // n_head          # each head gets an equal slice of C
        self.sa   = MultiHeadAttention(n_head, head_size)
        self.ff   = FeedForward(n_embd)
        self.ln1  = nn.LayerNorm(n_embd)      # normalise before attention
        self.ln2  = nn.LayerNorm(n_embd)      # normalise before MLP

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : [B, T, C]

        Pre-LN residual pattern:
            x = x + SubLayer(LayerNorm(x))
        """
        x = x + self.sa(self.ln1(x))   # [B, T, C] — self-attention branch
        x = x + self.ff(self.ln2(x))   # [B, T, C] — feed-forward branch
        return x                        # [B, T, C]


# ==============================================================================
# 7. GPT LANGUAGE MODEL
# ==============================================================================

class GPTLanguageModel(nn.Module):
    """
    Full character-level GPT:
        Token Embedding  +  Positional Embedding
        → n_layer Transformer Blocks
        → Final LayerNorm
        → Linear LM Head  (maps to vocab logits)
    """

    def __init__(self):
        super().__init__()
        # Token embeddings: each integer token id → learned C-dim vector
        self.token_embedding_table    = nn.Embedding(vocab_size, n_embd)
        # Positional embeddings: each position 0…T-1 → learned C-dim vector
        self.position_embedding_table = nn.Embedding(block_size, n_embd)

        # Stack of Transformer blocks
        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head) for _ in range(n_layer)]
        )

        # Final layer norm before the LM head (crucial for training stability)
        self.ln_f = nn.LayerNorm(n_embd)

        # Language model head: project from embedding dim → vocabulary logits
        self.lm_head = nn.Linear(n_embd, vocab_size)

        # Initialise weights (good practice; improves convergence)
        self.apply(self._init_weights)
        # Scale residual projections by 1/√n_layer  (GPT-2 trick)
        for pn, p in self.named_parameters():
            if pn.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    # ── Forward pass ──────────────────────────────────────────────────────────

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        """
        Parameters
        ----------
        idx     : LongTensor [B, T]   — token indices
        targets : LongTensor [B, T]   — ground-truth next tokens (optional)

        Returns
        -------
        logits : FloatTensor [B, T, vocab_size]
        loss   : scalar Tensor or None
        """
        B, T = idx.shape

        # Token + positional embeddings, summed element-wise → [B, T, C]
        tok_emb = self.token_embedding_table(idx)                           # [B, T, C]
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))  # [T, C]
        x = tok_emb + pos_emb   # broadcast: [B, T, C]

        # Pass through all Transformer blocks
        x = self.blocks(x)      # [B, T, C]
        x = self.ln_f(x)        # [B, T, C]  — final layer norm

        # Project to vocabulary logits
        logits = self.lm_head(x)  # [B, T, vocab_size]

        # Compute cross-entropy loss if targets are provided
        if targets is None:
            loss = None
        else:
            # PyTorch's cross_entropy expects [N, C] predictions and [N] targets
            B, T, V = logits.shape
            logits_flat  = logits.view(B * T, V)    # [B*T, vocab_size]
            targets_flat = targets.view(B * T)       # [B*T]
            loss = F.cross_entropy(logits_flat, targets_flat)

        return logits, loss

    # ── Autoregressive generation ──────────────────────────────────────────────

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 0.8, top_k: int = 40) -> torch.Tensor:
        """
        Autoregressively extend a context sequence by `max_new_tokens` tokens.

        Parameters
        ----------
        idx            : LongTensor [B, T]   — conditioning token ids
        max_new_tokens : int                 — how many new tokens to sample
        temperature    : float               — >1 = more random, <1 = sharper
        top_k          : int                 — restrict sampling to top-k logits

        Returns
        -------
        LongTensor [B, T + max_new_tokens]
        """
        self.eval()
        for _ in range(max_new_tokens):
            # Crop context to the last block_size tokens (fixed positional table)
            idx_cond = idx[:, -block_size:]                        # [B, ≤T]

            # Forward pass — we only need the last time-step's logits
            logits, _ = self(idx_cond)                             # [B, T, vocab_size]
            logits = logits[:, -1, :]                              # [B, vocab_size]

            # Temperature scaling
            logits = logits / temperature

            # Top-k filtering: keep only the k highest logits
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            # Convert logits → probabilities
            probs = F.softmax(logits, dim=-1)                      # [B, vocab_size]

            # Sample one token from the distribution
            idx_next = torch.multinomial(probs, num_samples=1)     # [B, 1]

            # Append sampled token and continue
            idx = torch.cat([idx, idx_next], dim=1)                # [B, T+1]

        return idx   # [B, T + max_new_tokens]


# ==============================================================================
# 8. TRAINING LOOP
# ==============================================================================

def train():
    model = GPTLanguageModel().to(device)
    num_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[INFO] Model parameters: {num_params:.2f}M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    print("\n" + "=" * 60)
    print("  TRAINING")
    print("=" * 60)

    for step in range(max_iters):

        # Periodically evaluate on train and val
        if step % eval_interval == 0 or step == max_iters - 1:
            losses = estimate_loss(model)
            print(
                f"  step {step:>5d} / {max_iters} | "
                f"train loss: {losses['train']:.4f} | "
                f"val loss:   {losses['val']:.4f}"
            )

        # Sample a mini-batch and compute loss
        xb, yb = get_batch("train")
        logits, loss = model(xb, yb)

        # Gradient update
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        # Gradient clipping — prevents exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    print("=" * 60)
    print("  Training complete!")
    print("=" * 60)
    return model


# ==============================================================================
# 9. INTERACTIVE CHATBOT LOOP
# ==============================================================================

def chat(model: GPTLanguageModel):
    """
    Terminal-based Q&A loop.
    Type a prompt → model continues / answers.
    Press Enter on an empty line to quit.
    """
    print("\n" + "=" * 60)
    print("  INTERACTIVE MODE  (empty line to exit)")
    print("=" * 60)
    print("  Tip: Start your prompt with a question from your training")
    print("  text so the model can complete it meaningfully.\n")

    model.eval()

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[INFO] Exiting.")
            break

        if not user_input:
            print("[INFO] Empty input — goodbye!")
            break

        # ── Encode and truncate to block_size ────────────────────────────────
        # Filter out characters the model hasn't seen during training
        safe_input = "".join(c for c in user_input if c in stoi)
        if not safe_input:
            print("[WARN] Input contains only unknown characters. Try again.\n")
            continue

        encoded = encode(safe_input)
        # Keep only the last block_size tokens (the model's maximum context)
        encoded = encoded[-block_size:]

        # Shape: [1, T]  — batch dimension of 1
        context = torch.tensor([encoded], dtype=torch.long, device=device)

        # ── Generate a response ───────────────────────────────────────────────
        max_new = 200   # characters to generate per response
        with torch.no_grad():
            output_ids = model.generate(context, max_new_tokens=max_new)

        # Decode only the *newly generated* tokens (skip the prompt)
        generated_tokens = output_ids[0, len(encoded):].tolist()
        response = decode(generated_tokens)

        print(f"GPT : {response}\n")


# ==============================================================================
# 10. ENTRY POINT
# ==============================================================================

if __name__ == "__main__":
    trained_model = train()
    chat(trained_model)