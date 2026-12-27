import math, torch, torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN
from transformers import PreTrainedModel, GenerationMixin, PretrainedConfig
from transformers.modeling_outputs import MoeCausalLMOutputWithPast
from model.config import DeuConfig

class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        # Computed in float32 for numerical stability, then cast back to the input dtype (bf16/fp16).
        return (self.weight * self.norm(x.float())).type_as(x)

# Rotary Position Embedding (RoPE) tables. Every pair of channels in a head is rotated by an angle that grows with
# the token's position; channel pair i rotates at frequency 1 / base^(2i/dim). Returns cos and sin tables of shape
# [end, dim] so attention can rotate queries and keys cheaply at any position.
# Intuition: think of a clock with 48 hands (D/2 = 96/2 channel pairs). Hand 0 spins fast (1 radian per token),
# the last hands spin extremely slowly. Fast hands tell apart neighbouring tokens, slow hands tell apart far-away
# ones. A token at position p has every hand turned to p * frequency.
def precompute_freqs_cis(dim: int, end: int = int(32 * 1024), rope_base: float = 1e6, rope_scaling: dict = None):
    freqs, attn_factor = 1.0 / (rope_base ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim)), 1.0
    if rope_scaling is not None: # YaRN: f'(i) = f(i)((1-γ) + γ/s), where γ∈[0,1] is linear ramp
        orig_max, factor, beta_fast, beta_slow, attn_factor = (
            rope_scaling.get("original_max_position_embeddings", 2048), rope_scaling.get("factor", 16),
            rope_scaling.get("beta_fast", 32.0), rope_scaling.get("beta_slow", 1.0), rope_scaling.get("attention_factor", 1.0)
        )
        if end / orig_max > 1.0:
            inv_dim = lambda b: (dim * math.log(orig_max / (b * 2 * math.pi))) / (2 * math.log(rope_base))
            low, high = max(math.floor(inv_dim(beta_fast)), 0), min(math.ceil(inv_dim(beta_slow)), dim // 2 - 1)
            ramp = torch.clamp((torch.arange(dim // 2, device=freqs.device).float() - low) / max(high - low, 0.001), 0, 1)
            freqs = freqs * (1 - ramp + ramp / factor)
    # t = positions 0..end-1; outer product gives angle[position, frequency].
    t = torch.arange(end, device=freqs.device)
    freqs = torch.outer(t, freqs).float()
    # Both halves of the head use the same angles (see rotate_half below).
    freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1) * attn_factor
    freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1) * attn_factor
    return freqs_cos, freqs_sin

# Rotate q and k by their position's angle. After this, the dot product q.k only depends on the DISTANCE between
# two tokens, which is how the model knows word order without learned position vectors.
#   Why: rotating q by angle a*m (position m) and k by a*n (position n) gives q.k = |q||k| cos(angle + a*(m-n)),
#   so only m - n survives. "the word 3 tokens back" looks the same at position 10 and at position 1000.
# This implementation pairs channel i with channel i + D/2 ('rotate_half' layout, as in Llama / Hugging Face),
# not neighbouring channels; it is the same maths with a different channel order.
def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    def rotate_half(x): return torch.cat((-x[..., x.shape[-1] // 2:], x[..., : x.shape[-1] // 2]), dim=-1)
    q_embed = ((q * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(q) * sin.unsqueeze(unsqueeze_dim))).to(q.dtype)
    k_embed = ((k * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(k) * sin.unsqueeze(unsqueeze_dim))).to(k.dtype)
    return q_embed, k_embed

# GQA helper: copy each of the 4 K/V heads n_rep (= 2) times so they line up with the 8 query heads.
# [B, T, kv_heads, D] -> [B, T, kv_heads * n_rep, D].
def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    bs, slen, num_key_value_heads, head_dim = x.shape
    if n_rep == 1: return x
    return (x[:, :, :, None, :].expand(bs, slen, num_key_value_heads, n_rep, head_dim).reshape(bs, slen, num_key_value_heads * n_rep, head_dim))

# Multi-head causal self-attention. For every token: build a query (what am I looking for), keys (what do I
# contain) and values (what do I pass on) for all tokens, score query against every earlier key, softmax the scores
# into weights, and take the weighted sum of values. 'Causal' = a token may only look at itself and earlier tokens.
#
#   Attention(Q, K, V) = softmax(Q K^T / sqrt(D) + causal_mask) V
#
# Shape walk-through for B = 1, T = 4 tokens:
#   x               [1, 4, 768]
#   q = q_proj(x)   [1, 4, 768] -> view [1, 4, 8, 96]    8 query heads
#   k = k_proj(x)   [1, 4, 384] -> view [1, 4, 4, 96]    4 key heads   (GQA)
#   v = v_proj(x)   [1, 4, 384] -> view [1, 4, 4, 96]    4 value heads
#   QK-norm + RoPE on q and k; repeat_kv: k, v -> [1, 4, 8, 96]; transpose -> [1, 8, 4, 96]
#   scores = q @ k^T [1, 8, 4, 4]    row i = how much token i looks at tokens 0..3 (future masked to -inf)
#   softmax(scores) @ v  [1, 8, 4, 96] -> merge heads [1, 4, 768] -> o_proj -> [1, 4, 768]
# Each of the 8 heads can learn a different "question" (e.g. one tracks the previous word, one the subject of
# the sentence); o_proj mixes their answers.
#
# KV cache (generation): when the model writes token 101, the keys/values of tokens 0..100 have not changed, so
# they are stored per layer and only the new token's q, k, v are computed. Cache size per token =
# 8 layers x 2 (k and v) x 4 kv-heads x 96 = 6,144 numbers; with 8 kv-heads (no GQA) it would be twice as big.
class Attention(nn.Module):
    def __init__(self, config: DeuConfig):
        super().__init__()
        self.num_key_value_heads = config.num_attention_heads if config.num_key_value_heads is None else config.num_key_value_heads
        self.n_local_heads = config.num_attention_heads
        self.n_local_kv_heads = self.num_key_value_heads
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        self.head_dim = config.head_dim
        self.is_causal = True
        # Linear projections from the hidden vector to queries / keys / values (no bias, as in modern LLMs).
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        # o_proj mixes the concatenated head outputs back into one hidden vector.
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=False)
        # QK-norm (as in Qwen3): normalising q and k per head keeps attention scores in a sane range and training
        # stable (without it, q.k can grow large and softmax collapses onto one token).
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.dropout = config.dropout
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention') and config.flash_attn

    # x: [B, T, H]. position_embeddings: (cos, sin) slices for these T positions.
    # past_key_value: cached (K, V) of earlier tokens during generation, so they are not recomputed every step.
    def forward(self, x, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        bsz, seq_len, _ = x.shape
        xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        # Split the last dimension into heads: [B, T, heads, head_dim].
        xq = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim)
        xk = xk.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xv = xv.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xq, xk = self.q_norm(xq), self.k_norm(xk)
        cos, sin = position_embeddings
        xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)
        # Generation with cache: prepend the stored keys/values of all earlier tokens.
        if past_key_value is not None:
            xk = torch.cat([past_key_value[0], xk], dim=1)
            xv = torch.cat([past_key_value[1], xv], dim=1)
        past_kv = (xk, xv) if use_cache else None
        # Expand K/V heads for GQA and move heads before time: [B, heads, T, head_dim], the layout attention expects.
        xq, xk, xv = (xq.transpose(1, 2), repeat_kv(xk, self.n_rep).transpose(1, 2), repeat_kv(xv, self.n_rep).transpose(1, 2))
        # Fast path: PyTorch's fused attention (FlashAttention-style) when there is no padding mask and no cache.
        # Otherwise fall back to the explicit formula softmax(q k^T / sqrt(d)) v below.
        if self.flash and (seq_len > 1) and (not self.is_causal or past_key_value is None) and (attention_mask is None or torch.all(attention_mask == 1)):
            output = F.scaled_dot_product_attention(xq, xk, xv, dropout_p=self.dropout if self.training else 0.0, is_causal=self.is_causal)
        else:
            # scores[b, h, i, j] = how much token i attends to token j. Divided by sqrt(head_dim) = sqrt(96) so the
            # dot products of 96 numbers do not get so big that softmax turns into a hard one-hot choice.
            scores = (xq @ xk.transpose(-2, -1)).float() / math.sqrt(self.head_dim)
            # Causal mask: -inf above the diagonal, so after softmax a token gives zero weight to future tokens.
            if self.is_causal: scores[:, :, :, -seq_len:] += torch.full((seq_len, seq_len), float("-inf"), device=scores.device).triu(1)
            # Padding mask: positions with attention_mask == 0 get a huge negative score, i.e. are ignored.
            if attention_mask is not None: scores += (1.0 - attention_mask.to(scores.dtype).unsqueeze(1).unsqueeze(2)) * -1e9
            output = self.attn_dropout(F.softmax(scores, dim=-1).type_as(xq)) @ xv
        # Merge heads back: [B, heads, T, D] -> [B, T, heads * D], then project to the hidden size.
        output = output.transpose(1, 2).reshape(bsz, seq_len, -1)
        output = self.resid_dropout(self.o_proj(output))
        return output, past_kv

# SwiGLU feed-forward block: down( silu(gate(x)) * up(x) ). The gate branch decides, per channel, how much of the
# up branch passes through. This is where most of the model's 'knowledge' parameters sit.
#   x [B, T, 768] --gate_proj--> [B, T, 2432] --silu--+
#                 --up_proj----> [B, T, 2432] --------* (element-wise) --down_proj--> [B, T, 768]
# silu(z) = z * sigmoid(z): ~0 for negative z, ~z for large positive z, smooth in between.
# Three matrices instead of the classic two, so F is ~pi*H (2432) instead of 4*H to keep the parameter count
# similar. Works on every token independently: no information moves between tokens here.
class FeedForward(nn.Module):
    def __init__(self, config: DeuConfig, intermediate_size: int = None):
        super().__init__()
        intermediate_size = intermediate_size or config.intermediate_size
        self.gate_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, config.hidden_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

# Mixture-of-Experts feed-forward. A router (self.gate) scores every expert for every token; each token is sent
# only to its top-k experts and their outputs are mixed by the router weights.
# Default (--use_moe 1): 4 experts, top-1. Each layer then holds 4 x 5.6M feed-forward weights, but every token
# only runs through one of them, so compute per token stays the same as the dense model while capacity grows.
# Example: router scores for one token = [0.1, 0.7, 0.15, 0.05] -> only expert 1 runs on it.
class MOEFeedForward(nn.Module):
    def __init__(self, config: DeuConfig):
        super().__init__()
        self.config = config
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.experts = nn.ModuleList([FeedForward(config, intermediate_size=config.moe_intermediate_size) for _ in range(config.num_experts)])
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        batch_size, seq_len, hidden_dim = x.shape
        # Flatten batch and time: every token is routed independently. [B*T, H]
        x_flat = x.view(-1, hidden_dim)
        # Router probabilities over experts for every token: [B*T, num_experts].
        scores = F.softmax(self.gate(x_flat), dim=-1)
        topk_weight, topk_idx = torch.topk(scores, k=self.config.num_experts_per_tok, dim=-1, sorted=False)
        if self.config.norm_topk_prob:
            if self.config.num_experts_per_tok > 1: 
                topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)
            else:
                # With top-1 routing the chosen expert's weight is forced to exactly 1.0 in the forward pass,
                # while the gradient still flows into the router through the 'straight-through' trick
                # (top1 - top1.detach() is 0 in value but still has a gradient).
                top1 = torch.topk(F.softmax(self.gate(x_flat.detach()), dim=-1), k=1, dim=-1, sorted=False)[0]
                topk_weight = top1 - top1.detach() + 1.0 # k=1: 1.0 forward on purpose, gradient via straight-through
        # Run each expert only on the tokens routed to it and add the weighted result into y.
        y = torch.zeros_like(x_flat)
        for i, expert in enumerate(self.experts):
            mask = (topk_idx == i)
            if mask.any():
                token_idx = mask.any(dim=-1).nonzero().flatten()
                weight = topk_weight[mask].view(-1, 1)
                y.index_add_(0, token_idx, (expert(x_flat[token_idx]) * weight).to(y.dtype))
            elif self.training:
                # An expert that got no tokens in this batch still has to take part in the graph, otherwise
                # distributed training (DDP) complains about unused parameters. 0 * sum(params) adds nothing but
                # keeps them connected.
                y[0, 0] += 0 * sum(p.sum() for p in expert.parameters())
        # Load-balancing loss: (fraction of tokens each expert received) x (average router probability per expert).
        # It is smallest when tokens are spread evenly, so adding it to the loss keeps all experts in use.
        if self.training and self.config.router_aux_loss_coef > 0:
            load = F.one_hot(topk_idx, self.config.num_experts).float().mean(0)
            self.aux_loss = (load * scores.mean(0)).sum() * self.config.num_experts * self.config.router_aux_loss_coef
        else:
            self.aux_loss = scores.new_zeros(1).squeeze()
        return y.view(batch_size, seq_len, hidden_dim)

# One Transformer layer, 'pre-norm' style: normalise, transform, add the result back to the input (residual).
# The residual path lets information and gradients pass straight through all 8 layers.
#   h = x + Attention(RMSNorm(x))        "gather information from other tokens"
#   y = h + FeedForward(RMSNorm(h))      "think about it, token by token"
# Every layer only ADDS a correction to the running 'residual stream'; nothing is ever overwritten.
# layer_id is not used by the dense block; it is kept so the signature matches other implementations.
