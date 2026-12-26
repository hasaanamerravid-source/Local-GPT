"""
A GPT language model, implemented from scratch in PyTorch.

The same architecture is used for the character model (train.py) and the BPE
token model (train_lm.py); only the vocabulary differs. Everything here is
written by hand -- no pretrained weights, no external tokenizer, no downloaded
data. The architecture is a decoder-only Transformer:

    tokens -> token embedding (+ positional info)
           -> N x [ Norm -> Causal Self-Attention -> residual
                     Norm -> Feed-Forward Network -> residual ]
           -> Norm -> linear head -> logits over the vocabulary

Only the low-level building blocks come from PyTorch (Linear, LayerNorm,
Dropout, etc.). The attention math, masking, residual wiring and sampling are
all defined below.

Modern building blocks (all opt-in through `GPTConfig`, and each one no-ops to
the original behaviour when left at its default, so older checkpoints keep
loading and producing identical shapes):

  Norm   LayerNorm or RMSNorm           (norm="layernorm" | "rmsnorm")
  Pos    learned or rotary (RoPE)       (pos="learned" | "rope")
  FFN    GELU MLP or SwiGLU             (mlp="gelu" | "swiglu")
  Attn   multi-head or grouped-query    (n_kv_head=0 -> same as n_head)

Two changes are on by default because they change speed only, never the maths:

  * KV caching during generation -- each new token is computed in O(1) instead
    of re-running the whole sequence, turning generation from O(T^2) into O(T).
  * PyTorch's fused attention (Flash Attention) via F.scaled_dot_product_attention
    when the installed PyTorch provides it, with the hand-written path kept as a
    fallback for older versions.
"""

import math
import time
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F

try:
    import torch.utils.checkpoint as _checkpoint
except Exception:  # pragma: no cover - only missing on very old PyTorch
    _checkpoint = None

# PyTorch 2.0+ ships a fused, memory-efficient attention kernel (Flash Attention
# on capable hardware). When it is present we use it; otherwise we fall back to
# the hand-written attention math, so the model still runs everywhere.
_HAS_SDPA = hasattr(F, "scaled_dot_product_attention")


@dataclass
class GPTConfig:
    vocab_size: int = 256   # number of distinct characters/tokens
    block_size: int = 128   # maximum context length (how far back it can look)
    n_layer: int = 16       # number of Transformer blocks
    n_head: int = 6         # number of attention heads per block
    n_embd: int = 384       # embedding / hidden dimension
    dropout: float = 0.1    # dropout probability

    # --- optional modern upgrades; the defaults reproduce the classic model ---
    n_kv_head: int = 0              # 0 = n_head (plain multi-head); fewer = GQA
    norm: str = "layernorm"         # "layernorm" | "rmsnorm"
    pos: str = "learned"            # "learned" | "rope"
    mlp: str = "gelu"               # "gelu" | "swiglu"
    bias: bool = True               # keep biases in the linear layers
    gradient_checkpointing: bool = False   # trade compute for memory in training
    use_sdpa: bool = True           # use fused attention when available

    def __post_init__(self):
        if not self.n_kv_head:
            self.n_kv_head = self.n_head
        assert self.n_embd % self.n_head == 0, "n_embd must be divisible by n_head"
        assert self.n_head % self.n_kv_head == 0, "n_head must be a multiple of n_kv_head"


class RMSNorm(nn.Module):
    """Root-mean-square LayerNorm: same purpose, no mean subtraction or bias.

    Cheaper than LayerNorm and the modern default in many LLMs.
    """

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return norm * self.weight


def make_norm(config):
    """Build the configured normalisation layer."""
    if config.norm == "rmsnorm":
        return RMSNorm(config.n_embd)
    return nn.LayerNorm(config.n_embd)


class RotaryEmbedding(nn.Module):
    """Rotary position embeddings (RoPE), computed on the fly.

    Instead of adding a learned vector for each position, RoPE rotates each
    query/key vector by an angle proportional to its position. Relative position
    then falls out of the dot product, which generalises better and removes the
    hard block_size limit on the position table.
    """

    def __init__(self, head_dim, max_pos, base=10000.0):
        super().__init__()
        assert head_dim % 2 == 0, "RoPE needs an even head dimension"
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        positions = torch.arange(max_pos).float()
        freqs = torch.outer(positions, inv_freq)          # (max_pos, head_dim/2)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def forward(self, q, k, offset=0):
        """Rotate q and k (B, n_head, T, head_dim) at the given position offset."""
        T = q.size(-2)
        if offset + T > self.cos.size(0):
            raise IndexError(
                f"RoPE position {offset + T} exceeds the maximum position "
                f"{self.cos.size(0)} (block_size)")
        cos = self.cos[offset:offset + T].to(q.dtype)[None, None]   # (1,1,T,dh/2)
        sin = self.sin[offset:offset + T].to(q.dtype)[None, None]

        def rotate(x):
            x1, x2 = x[..., 0::2], x[..., 1::2]
            out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
            out[..., 0::2] = x1 * cos - x2 * sin
            out[..., 1::2] = x1 * sin + x2 * cos
            return out

        return rotate(q), rotate(k)


class CausalSelfAttention(nn.Module):
    """Multi-head (optionally grouped-query) self-attention with a KV cache."""

    def __init__(self, config: GPTConfig, rope=None):
        super().__init__()
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.dropout = config.dropout
        self.rope = rope
        self.use_sdpa = config.use_sdpa and _HAS_SDPA
        # How many query heads share one key/value head (1 = plain multi-head).
        self.kv_group = config.n_head // config.n_kv_head

        # One projection for queries plus one for the (possibly shared) keys and
        # values. GQA shrinks the kv part, which saves cache memory and compute.
        kv_dim = self.n_kv_head * self.head_dim
        self.c_attn = nn.Linear(config.n_embd, config.n_embd + 2 * kv_dim,
                                bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Lower-triangular causal mask (1 = allowed, 0 = masked out). Only used by
        # the hand-written attention path; the fused kernel derives it internally.
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(config.block_size, config.block_size)).view(
                1, 1, config.block_size, config.block_size
            ),
            persistent=False,
        )

    def _split_heads(self, x, B, T):
        return x.view(B, T, -1, self.head_dim).transpose(1, 2)

    def forward(self, x, past_key=None, past_value=None, use_cache=False, rope_offset=0):
        B, T, C = x.size()

        qkv = self.c_attn(x)
        q, k, v = qkv.split(
            [self.n_embd, self.n_kv_head * self.head_dim, self.n_kv_head * self.head_dim],
            dim=2,
        )
        q = self._split_heads(q, B, T)   # (B, n_head,    T, head_dim)
        k = self._split_heads(k, B, T)   # (B, n_kv_head, T, head_dim)
        v = self._split_heads(v, B, T)

        # Rotate the NEW tokens before anything is cached: each position's key is
        # rotated by its own angle once, and the cached copy is already rotated,
        # so concatenation stays consistent across steps. (v is never rotated.)
        if self.rope is not None:
            q, k = self.rope(q, k, offset=rope_offset)

        # Fold in the keys/values from earlier steps when generating.
        if past_key is not None:
            k = torch.cat((past_key, k), dim=2)
            v = torch.cat((past_value, v), dim=2)
        present = (k, v) if use_cache else None

        # Grouped-query attention: let each kv head serve `kv_group` query heads.
        # Done after caching so the stored keys/values stay compact.
        if self.kv_group > 1:
            k = k.repeat_interleave(self.kv_group, dim=1)
            v = v.repeat_interleave(self.kv_group, dim=1)

        T_q, T_k = q.size(2), k.size(2)

        if self.use_sdpa:
            # Fused attention. A square causal mask when there is no cache;
            # otherwise the fast kernel needs no mask for a single new token, or
            # an explicit offset mask when several tokens arrive at once.
            attn_bias = None
            is_causal = False
            if past_key is None:
                is_causal = True                       # standard square causal mask
            elif T_q > 1:
                attn_bias = self._offset_mask(T_q, T_k, rope_offset, q.device)
            y = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attn_bias,
                is_causal=is_causal,
                dropout_p=self.dropout if self.training else 0.0,
            )
        else:
            att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            if past_key is None:
                att = att.masked_fill(self.mask[:, :, :T_q, :T_k] == 0, float("-inf"))
            elif T_q > 1:
                att = att.masked_fill(~self._offset_mask(T_q, T_k, rope_offset, q.device),
                                      float("-inf"))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v

        y = y.transpose(1, 2).contiguous().view(B, T_q, C)
        y = self.resid_dropout(self.c_proj(y))
        return (y, present) if use_cache else y

    @staticmethod
    def _offset_mask(T_q, T_k, offset, device):
        """Bool mask (True = keep) for cached decoding: query i sees keys <= offset+i."""
        q_pos = torch.arange(offset, offset + T_q, device=device)[:, None]
        k_pos = torch.arange(0, T_k, device=device)[None, :]
        return k_pos <= q_pos


class MLP(nn.Module):
    """Position-wise feed-forward network (GELU, or SwiGLU when configured)."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        if config.mlp == "swiglu":
            # SwiGLU needs two up-projections (gate + value); the hidden width is
            # reduced to ~8/3 * n_embd so total params match a 4x GELU MLP.
            hidden = int(8 * config.n_embd / 3)
            hidden += (-hidden) % 64                      # round to a multiple of 64
            self.w_gate = nn.Linear(config.n_embd, hidden, bias=config.bias)
            self.w_up = nn.Linear(config.n_embd, hidden, bias=config.bias)
            self.w_down = nn.Linear(hidden, config.n_embd, bias=config.bias)
        else:
            self.fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
            self.proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        if hasattr(self, "w_gate"):
            x = F.silu(self.w_gate(x)) * self.w_up(x)
            x = self.w_down(x)
        else:
            x = self.fc(x)
            x = F.gelu(x)
            x = self.proj(x)
        return self.dropout(x)


class Block(nn.Module):
    """One Transformer block: attention + feed-forward, both with residuals."""

    def __init__(self, config: GPTConfig, rope=None):
        super().__init__()
        self.ln_1 = make_norm(config)
        self.attn = CausalSelfAttention(config, rope=rope)
        self.ln_2 = make_norm(config)
        self.mlp = MLP(config)

    def forward(self, x, past_key=None, past_value=None, use_cache=False, rope_offset=0):
        attn_out = self.attn(self.ln_1(x), past_key, past_value, use_cache, rope_offset)
        if use_cache:
            attn_out, present = attn_out
        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        return (x, present) if use_cache else x


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        modules = dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),   # token embeddings
            drop=nn.Dropout(config.dropout),
            ln_f=make_norm(config),
        )
        # RoPE replaces the learned position table entirely.
        rope = None
        if config.pos == "rope":
            rope = RotaryEmbedding(config.n_embd // config.n_head, config.block_size)
        else:
            modules["wpe"] = nn.Embedding(config.block_size, config.n_embd)

        self.transformer = nn.ModuleDict(modules)
        self.rope = rope
        self.transformer.h = nn.ModuleList(
            [Block(config, rope=rope) for _ in range(config.n_layer)]
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying: the output head shares weights with the token embeddings.
        self.transformer.wte.weight = self.lm_head.weight

        self.apply(self._init_weights)
        self._scale_residual_projections()

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _scale_residual_projections(self):
        """GPT-2 init trick: shrink the residual output projections so the
        pre-activations do not grow with depth. Ignored for old checkpoints,
        which overwrite these weights on load."""
        std = 0.02 / math.sqrt(2 * self.config.n_layer)
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear) and name.endswith(("c_proj", "proj", "w_down")):
                nn.init.normal_(module.weight, mean=0.0, std=std)

    def forward(self, idx, targets=None, past_key_values=None, use_cache=False):
        """Run the model.

        Returns (logits, loss) as before. When `use_cache=True` it additionally
        returns the per-layer (key, value) cache, so generation can feed one new
        token at a time instead of the whole sequence.
        """
        B, T = idx.size()
        assert T <= self.config.block_size, "sequence longer than block_size"

        past_len = 0
        if past_key_values is not None and past_key_values[0] is not None:
            past_len = past_key_values[0][0].size(2)

        tok_emb = self.transformer.wte(idx)                 # (B, T, n_embd)
        if self.rope is None:
            pos = torch.arange(past_len, past_len + T, dtype=torch.long, device=idx.device)
            x = tok_emb + self.transformer.wpe(pos)
        else:
            x = tok_emb
        x = self.transformer.drop(x)

        presents = [] if use_cache else None
        for i, block in enumerate(self.transformer.h):
            past = past_key_values[i] if past_key_values is not None else None
            pk, pv = past if past is not None else (None, None)
            if use_cache:
                x, present = block(x, pk, pv, True, past_len)
                presents.append(present)
            elif self.config.gradient_checkpointing and self.training and _checkpoint is not None:
                x = _checkpoint.checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)

        x = self.transformer.ln_f(x)

        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1
            )
            return (logits, loss, presents) if use_cache else (logits, loss)

        # Inference: only the final position's logits are needed.
        logits = self.lm_head(x[:, [-1], :])
        return (logits, None, presents) if use_cache else (logits, None)

    @staticmethod
    def _apply_top_p(logits, top_p):
        """Keep the smallest set of tokens whose cumulative probability >= top_p."""
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(probs, dim=-1)
        remove = cumulative > top_p
        # Shift right so the first token that crosses the threshold is kept.
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        return torch.empty_like(logits).scatter_(1, sorted_idx, sorted_logits)

    @staticmethod
    def _apply_min_p(logits, min_p):
        """Drop every token whose probability is below `min_p` times the top
        token's probability. Unlike top-p this adapts to how peaked the
        distribution is, so it keeps more tokens when the model is unsure and
        fewer when it is confident. min_p=1.0 keeps only the argmax."""
        probs = F.softmax(logits, dim=-1)
        threshold = min_p * probs.max(dim=-1, keepdim=True).values
        return logits.masked_fill(probs < threshold, float("-inf"))

    @staticmethod
    def _ban_repeated_ngrams(idx, logits, n):
        """Forbid any token that would repeat an n-gram already present in `idx`."""
        B, T = idx.size()
        if T < n:
            return
        for b in range(B):
            seq = idx[b].tolist()
            prefix = tuple(seq[-(n - 1):]) if n > 1 else ()
            banned = set()
            for i in range(T - n + 1):
                gram = tuple(seq[i:i + n - 1]) if n > 1 else ()
                if gram == prefix:
                    banned.add(seq[i + n - 1])
            for tok in banned:
                logits[b, tok] = float("-inf")

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None,
                 top_p=None, min_p=None, repetition_penalty=1.0,
                 no_repeat_ngram_size=0, eos_id=None, timings=None,
                 on_token=None, should_stop=None):
        """Autoregressively sample new tokens given a starting context `idx`.

        Uses a KV cache, so each step costs one new token instead of a full
        re-run of the sequence. Keeps the decoding controls that stop a small
        model from looping and running past the end of its answer: a repetition
        penalty, an optional no-repeat n-gram ban, nucleus (top-p) sampling and
        an EOS stop. When `timings` is a list, one millisecond figure per
        generated token is appended to it (used by the telemetry layer to
        report TTFT and inter-token latency).

        `on_token` (optional) is called with each newly sampled token id, and
        `should_stop` (optional) is polled before every step; both power live
        streaming and the web UI's STOP button without changing the return
        shape (the full generated sequence).
        """
        was_training = self.training
        self.eval()
        window = self.config.block_size
        idx = idx[:, -window:]
        past = None

        try:
            for _ in range(max_new_tokens):
                if should_stop is not None and should_stop():
                    break
                step_started = time.perf_counter()
                # Once the cache fills the window there is no room for another
                # key, so drop it and re-prefill from the tail of the sequence.
                # This keeps the old sliding-window behaviour: a request for more
                # tokens than fit in one window still produces them all, just
                # without the cache speed-up for those extra steps.
                if past is not None and past[0][0].size(2) >= window:
                    past = None

                inp = idx[:, -window:] if past is None else idx[:, -1:]
                logits, _, past = self(inp, past_key_values=past, use_cache=True)
                logits = logits[:, -1, :].clone()

                # Penalise tokens that have already appeared, so the model does
                # not get stuck repeating the same word or phrase.
                if repetition_penalty and repetition_penalty != 1.0:
                    for b in range(idx.size(0)):
                        seen = set(idx[b].tolist())
                        for tok in seen:
                            if logits[b, tok] > 0:
                                logits[b, tok] /= repetition_penalty
                            else:
                                logits[b, tok] *= repetition_penalty

                if no_repeat_ngram_size and no_repeat_ngram_size > 0:
                    self._ban_repeated_ngrams(idx, logits, no_repeat_ngram_size)

                logits = logits / max(temperature, 1e-8)

                if top_k:
                    k = min(top_k, logits.size(-1))
                    values, _ = torch.topk(logits, k)
                    logits[logits < values[:, [-1]]] = float("-inf")

                if top_p is not None and 0 < top_p < 1.0:
                    logits = self._apply_top_p(logits, top_p)

                if min_p is not None and 0.0 < min_p <= 1.0:
                    logits = self._apply_min_p(logits, min_p)

                probs = F.softmax(logits, dim=-1)
                # Every token can be masked out in pathological cases (a tight
                # n-gram ban on a tiny vocabulary). Fall back to greedy over the
                # finite logits, then to token 0, instead of raising.
                if not torch.isfinite(probs).all() or (probs.sum(-1) <= 0).any():
                    fallback = torch.where(torch.isfinite(logits), logits,
                                           torch.full_like(logits, float("-inf")))
                    next_id = fallback.argmax(dim=-1, keepdim=True)
                    next_id[~torch.isfinite(fallback).any(-1, keepdim=True)] = 0
                else:
                    next_id = torch.multinomial(probs, num_samples=1)

                idx = torch.cat((idx, next_id), dim=1)
                if timings is not None:
                    timings.append(round((time.perf_counter() - step_started) * 1000, 3))

                if eos_id is not None and (next_id == eos_id).all():
                    break
                if on_token is not None:
                    on_token(int(next_id.item()))
        finally:
            if was_training:
                self.train()

        return idx

    # -- speculative decoding ---------------------------------------------

    @staticmethod
    def _filtered_dist(logits, temperature, top_k, top_p, min_p=None):
        """Turn a row of logits into a probability distribution after applying
        temperature, top-k, top-p and min-p filtering. `temperature <= 0` means
        greedy, which is returned as a one-hot on the argmax (so the draft/target
        agreement test below reduces to exact argmax matching)."""
        if temperature is None or temperature <= 0:
            probs = torch.zeros_like(logits)
            probs.scatter_(-1, logits.argmax(dim=-1, keepdim=True), 1.0)
            return probs
        scaled = logits / temperature
        if top_k:
            k = min(top_k, scaled.size(-1))
            cutoff = torch.topk(scaled, k, dim=-1)[0][:, [-1]]
            scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))
        if top_p is not None and 0.0 < top_p < 1.0:
            scaled = GPT._apply_top_p(scaled, top_p)
        if min_p is not None and 0.0 < min_p <= 1.0:
            scaled = GPT._apply_min_p(scaled, min_p)
        probs = F.softmax(scaled, dim=-1)
        # A row can be all -inf (a very tight top-k/top-p); fall back to uniform
        # so multinomial and the acceptance ratio stay well-defined.
        bad = ~torch.isfinite(probs).all(dim=-1, keepdim=True)
        bad |= probs.sum(dim=-1, keepdim=True) <= 0
        if bad.any():
            uniform = torch.full_like(probs, 1.0 / probs.size(-1))
            probs = torch.where(bad, uniform, probs)
        return probs

    @torch.no_grad()
    def generate_speculative(self, draft_model, idx, max_new_tokens, draft_steps=4,
                             temperature=1.0, top_k=None, top_p=None, min_p=None,
                             eos_id=None):
        """Speculative (draft-and-verify) decoding.

        A small `draft_model` proposes up to `draft_steps` tokens, then this (the
        target) model scores all of them in a *single* forward pass and keeps the
        ones it agrees with. The target is the authority: the result is provably
        the same distribution as running the target model alone (and, under
        greedy, exactly the same tokens), but with far fewer target forward
        passes -- a big speed-up when the draft agrees often, and never slower
        than plain decoding in target-forward count than the tokens accepted.

        The draft only needs to share the same vocabulary. Because the target
        model's embeddings are tied to its output head, the draft is expected to
        have been trained with the same tokenizer (same `vocab_size`).

        Batch size must be 1 (the normal way a chat turns are generated).
        """
        assert idx.size(0) == 1, "generate_speculative supports batch size 1"
        was_training = self.training
        draft_was_training = draft_model.training
        self.eval()
        draft_model.eval()
        # Never look further than either model's context allows.
        window = min(self.config.block_size, draft_model.config.block_size)
        greedy = temperature is None or temperature <= 0
        idx = idx[:, -window:]
        produced = 0

        try:
            while produced < max_new_tokens:
                draft_n = min(draft_steps, max_new_tokens - produced, window)
                if draft_n <= 0:
                    break

                # --- draft phase: the cheap model proposes tokens ------------
                base = idx[:, -window:]           # only the last `window` tokens feed the models
                drafted_tokens, drafted_dist = [], []
                cur = base
                for _ in range(draft_n):
                    dlogits, _ = draft_model(cur)
                    q = self._filtered_dist(dlogits[:, -1, :], temperature, top_k, top_p, min_p)
                    tok = q.argmax(dim=-1) if greedy else torch.multinomial(q, 1).squeeze(-1)
                    drafted_tokens.append(tok)                  # (1,)
                    drafted_dist.append(q)                      # (1, V)
                    cur = torch.cat((cur, tok.view(1, 1)), dim=1)
                    if cur.size(1) > window:
                        cur = cur[:, -window:]

                # --- verify: one target pass over (context + proposals) ------
                drafted_seq = torch.stack(drafted_tokens, dim=1)          # (1, draft_n)
                seq = torch.cat((base, drafted_seq), dim=1)               # (1, L+draft_n)
                if seq.size(1) > window:
                    seq = seq[:, -window:]
                L = seq.size(1) - draft_n
                target_logits, _ = self(seq, targets=seq)                 # (1, seq_len, V)
                target_probs = [
                    self._filtered_dist(target_logits[:, L + i - 1, :], temperature, top_k, top_p, min_p)
                    for i in range(draft_n)
                ]

                # --- accept / reject ------------------------------------------
                accepted, extra = [], None
                for i in range(draft_n):
                    tok = drafted_tokens[i]                               # (1,)
                    p = target_probs[i]                                   # (1, V)
                    if greedy:
                        if int(p.argmax(-1).item()) == int(tok.item()):
                            accepted.append(tok)
                            continue
                        extra = p.argmax(-1)                              # (1,)
                        break
                    q = drafted_dist[i]                                   # (1, V)
                    qx = float(q[0, tok[0]].item())
                    px = float(p[0, tok[0]].item())
                    u = float(torch.rand(1).item())
                    if u <= min(1.0, px / max(qx, 1e-12)):
                        accepted.append(tok)
                        continue
                    # Rejected: sample from the residual distribution
                    # max(0, p - q), normalised -- this is what makes the whole
                    # procedure sample exactly from p (the target).
                    resid = (p - q).clamp_min(0.0)
                    resid = resid / resid.sum().clamp_min(1e-12)
                    extra = torch.multinomial(resid, 1).squeeze(-1)
                    break

                new_tokens = accepted if extra is None else accepted + [extra]
                for t in new_tokens:
                    idx = torch.cat((idx, t.view(1, 1)), dim=1)
                    produced += 1
                    if eos_id is not None and int(t.item()) == eos_id:
                        return idx
        finally:
            if was_training:
                self.train()
            if draft_was_training:
                draft_model.train()

        return idx

    @torch.no_grad()
    def generate_beam(self, idx, max_new_tokens, num_beams=4, length_penalty=1.0,
                      eos_id=None):
        """Beam search: keep the `num_beams` most probable partial sequences.

        Unlike sampling, beam search is deterministic and searches for a
        high-probability completion rather than drawing one. `length_penalty`
        (alpha) divides the score by length**alpha when comparing beams of
        different lengths, so alpha=0 prefers short sequences and alpha=1 (the
        default) favours longer, more complete ones. Batch size must be 1.
        """
        assert idx.size(0) == 1, "generate_beam supports batch size 1"
        assert num_beams >= 1, "num_beams must be at least 1"
        was_training = self.training
        self.eval()
        window = self.config.block_size
        prompt = idx[:, -window:]
        prompt_len = prompt.size(1)
        try:
            beams = [(prompt, 0.0)]          # (tokens (1, T), cumulative log-prob)
            finished = []
            for _ in range(max_new_tokens):
                candidates = []
                for seq, score in beams:
                    logits, _ = self(seq[:, -window:])
                    log_probs = F.log_softmax(logits[:, -1, :], dim=-1)     # (1, V)
                    top = torch.topk(log_probs, num_beams, dim=-1)
                    for value, token in zip(top.values[0], top.indices[0]):
                        new_seq = torch.cat((seq, token.view(1, 1)), dim=1)
                        candidates.append((new_seq, score + float(value.item())))
                # Keep the best `num_beams` *unfinished* beams; park finished ones.
                candidates.sort(key=lambda item: item[1], reverse=True)
                beams = []
                for seq, score in candidates:
                    if eos_id is not None and int(seq[0, -1].item()) == eos_id:
                        finished.append((seq, score))
                    else:
                        beams.append((seq, score))
                    if len(beams) >= num_beams:
                        break
                if not beams:
                    break

            pool = beams + finished
            if not pool:
                return prompt

            def normalised(item):
                seq, score = item
                length = max(1, seq.size(1) - prompt_len)
                return score / (length ** length_penalty)

            best = max(pool, key=normalised)
            return best[0]
        finally:
            if was_training:
                self.train()

    def num_params(self):
        return sum(p.numel() for p in self.parameters())
