# ==================================================================================================================
# DeuModels: a small decoder-only Transformer language model (same design family as Llama / Qwen3).
#
# ARCHITECTURE GUIDE  (read top to bottom once; the classes below appear in the same order)
# ------------------------------------------------------------------------------------------------------------------
# Symbols: B = batch size, T = sequence length (tokens), H = hidden_size = 768, V = vocab_size = 6400,
#          L = num_hidden_layers = 8, nh = 8 query heads, nkv = 4 key/value heads, D = head_dim = H / nh = 96,
#          F = intermediate_size = 2432 (feed-forward width).
#
#   "The cat sat"  --tokenizer-->  input_ids [B, T]          e.g. [[1, 412, 2033, 977]]  (1 = <|im_start|>)
#        |
#        v
#   embed_tokens: look up one learned 768-number vector per token id        -> hidden [B, T, 768]
#        |
#        |   +------------------------- DeuBlock, repeated L = 8 times ------------------------------+
#        |   |                                                                                            |
#        +---|--> RMSNorm --> Attention (GQA + RoPE + QK-norm) --> (+) <-- residual: add the input back     |
#        |   |      tokens exchange information: each token reads from itself and EARLIER tokens         |
#        |   |                                                                                            |
#        +---|--> RMSNorm --> FeedForward (SwiGLU, or MoE)    --> (+) <-- residual                       |
#        |   |      each token is transformed on its own: this is where most "knowledge" is stored       |
#        |   +--------------------------------------------------------------------------------------------+
#        v
#   final RMSNorm                                                           -> hidden [B, T, 768]
#   lm_head: 768 -> 6400 linear (shares its matrix with embed_tokens)      -> logits [B, T, 6400]
#        |
#        +-- training:   logits at position t are scored against the real token at t+1 (cross-entropy)
#        +-- generation: softmax(logits of the LAST position) -> pick a token -> append -> repeat
#
# Where the 63.9M parameters are (dense model, default config; check with sum(p.numel() for p in model.parameters())):
#   embed_tokens (= lm_head, tied)         6400 x 768                                 =  4,915,200   ( 7.7 %)
#   per layer, attention                   q 768x768 + k 768x384 + v 768x384 + o 768x768
#                                          + q_norm/k_norm 2 x 96                     =  1,769,664
#   per layer, feed-forward (SwiGLU)       gate 768x2432 + up 768x2432 + down 2432x768 =  5,603,328
#   per layer, 2 RMSNorms                  2 x 768                                    =      1,536
#   8 layers                               8 x 7,374,528                              = 58,996,224   (92.3 %)
#   final norm                                                                        =        768
#   total                                                                             = 63,912,192   ("64M")
#   -> about 70 % of all weights are feed-forward layers, 22 % attention, 8 % the token table.
#
# Design choices and why (each is explained again where it is implemented):
#   * Pre-norm residual blocks: x = x + f(norm(x)). Training stays stable without warm-up tricks, because the
#     residual "highway" carries the signal and the gradient straight through all layers.
#   * RMSNorm instead of LayerNorm: only rescales, no mean subtraction. Cheaper, works just as well.
#   * RoPE (rotary position embedding): position is injected by rotating q and k, so attention scores depend on
#     the distance between tokens. No learned position table, and the context can be stretched later (YaRN).
#   * GQA (grouped-query attention): 8 query heads share 4 K/V heads. Halves the KV cache in generation.
#   * QK-norm: RMSNorm on q and k per head (as in Qwen3). Keeps attention logits from blowing up.
#   * SwiGLU feed-forward: a gated MLP; better than plain ReLU/GELU MLPs at the same parameter count.
#   * Tied embeddings: the input table and output head are one matrix. Saves 4.9M parameters (8 % of the model).
#   * Optional MoE: replace each feed-forward block by several "experts" and let a router choose per token.
#
# Cost intuition: one forward+backward pass costs about 6 x parameters x tokens FLOPs (~6 x 64M per token), plus
# the attention term that grows with T^2. With T = 340 (pretrain) the parameter term dominates.
#
# What other files use from here: trainers build DeuForCausalLM(DeuConfig(...)); model_lora.py adds
# LoRA adapters to its nn.Linear layers; the VLM / omni projects subclass it and feed image / audio vectors in
# place of some token embeddings; scripts/convert_model.py saves it in Hugging Face format for lm-eval.
# ==================================================================================================================
import math, torch, torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN
from transformers import PreTrainedModel, GenerationMixin, PretrainedConfig
from transformers.modeling_outputs import MoeCausalLMOutputWithPast

# #########################################################################################################
#                                     DeuModels Config
# #########################################################################################################
# Every size / shape setting of the model lives in this config. It is saved next to converted models as
# config.json, and every trainer builds one from its --hidden_size / --num_hidden_layers / --use_moe flags.
import math, torch, torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN
from transformers import PreTrainedModel, GenerationMixin, PretrainedConfig
from transformers.modeling_outputs import MoeCausalLMOutputWithPast
from model.config import DeuConfig
from model.layers.layers import RMSNorm, precompute_freqs_cis, Attention, FeedForward, MOEFeedForward

class DeuBlock(nn.Module):
    def __init__(self, layer_id: int, config: DeuConfig):
        super().__init__()
        self.self_attn = Attention(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = FeedForward(config) if not config.use_moe else MOEFeedForward(config)

    def forward(self, hidden_states, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        residual = hidden_states
        hidden_states, present_key_value = self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings,
            past_key_value, use_cache, attention_mask
        )
        hidden_states += residual
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states, present_key_value

# The stack of layers without the output head: tokens in, final hidden states out.
# The VLM / omni models reuse this unchanged: they only replace some rows of the embedding output with image or
# audio vectors before the layers run.
class DeuModel(nn.Module):
    def __init__(self, config: DeuConfig):
        super().__init__()
        self.config = config
        self.vocab_size, self.num_hidden_layers = config.vocab_size, config.num_hidden_layers
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList([DeuBlock(l, config) for l in range(self.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # Rotary tables are computed once and stored as non-persistent buffers (not saved in checkpoints).
        freqs_cos, freqs_sin = precompute_freqs_cis(dim=config.head_dim, end=config.max_position_embeddings, rope_base=config.rope_theta, rope_scaling=config.rope_scaling)
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

    # Returns (hidden_states [B, T, H], new KV cache per layer, MoE auxiliary loss).
    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False, **kwargs):
        batch_size, seq_length = input_ids.shape
        # A transformers Cache object is not supported here; fall back to this model's own list-of-tuples cache.
        if hasattr(past_key_values, 'layers'): past_key_values = None
        past_key_values = past_key_values or [None] * len(self.layers)
        # start_pos = how many tokens are already in the cache, so new tokens get the right positions.
        start_pos = past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0
        hidden_states = self.dropout(self.embed_tokens(input_ids))
        # Recompute RoPE buffers lost during meta-device init (transformers>=5.x)
        if self.freqs_cos[0, 0] == 0:
            freqs_cos, freqs_sin = precompute_freqs_cis(dim=self.config.head_dim, end=self.config.max_position_embeddings, rope_base=self.config.rope_theta, rope_scaling=self.config.rope_scaling)
            self.freqs_cos, self.freqs_sin = freqs_cos.to(hidden_states.device), freqs_sin.to(hidden_states.device)
        position_embeddings = (self.freqs_cos[start_pos:start_pos + seq_length], self.freqs_sin[start_pos:start_pos + seq_length])
        presents = []
        for layer, past_key_value in zip(self.layers, past_key_values):
            hidden_states, present = layer(
                hidden_states,
                position_embeddings,
                past_key_value=past_key_value,
                use_cache=use_cache,
                attention_mask=attention_mask
            )
            presents.append(present)
        hidden_states = self.norm(hidden_states)
        # Sum of every MoE layer's load-balancing loss (0 for the dense model); trainers add it to the main loss.
        aux_loss = sum([l.mlp.aux_loss for l in self.layers if isinstance(l.mlp, MOEFeedForward)], hidden_states.new_zeros(1).squeeze())
        return hidden_states, presents, aux_loss

# The full language model: DeuModel + lm_head that turns hidden states into next-token scores.
# Inheriting PreTrainedModel / GenerationMixin makes it loadable and usable through the Hugging Face API.
# lm_head computes hidden . embedding_row for every vocabulary token: a token scores high when the final hidden
# vector points in the same direction as that token's embedding (this is why sharing the matrix works).
# Usage:
#   model = DeuForCausalLM(DeuConfig())
#   out = model(input_ids, labels=input_ids)   # out.loss, out.logits [B, T, 6400], out.aux_loss (MoE only)
#   ids = model.generate(input_ids, max_new_tokens=100)
class DeuForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = DeuConfig
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    def __init__(self, config: DeuConfig = None):
        self.config = config or DeuConfig()
        super().__init__(self.config)
        self.model = DeuModel(self.config)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)
        if self.config.tie_word_embeddings: self.model.embed_tokens.weight = self.lm_head.weight
        self.post_init()

    # labels: same shape as input_ids; -100 marks positions that must not be learned (padding, user turns in SFT).
    # logits_to_keep > 0 computes logits only for the last N positions (saves memory during generation / RL).
    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False, logits_to_keep=0, labels=None, **kwargs):
        hidden_states, past_key_values, aux_loss = self.model(input_ids, attention_mask, past_key_values, use_cache, **kwargs)
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])
        loss = None
        if labels is not None:
            # Cross-entropy equation, over the set M of positions whose label is not -100:
            #   p_t(v) = exp(z_t[v]) / sum_{v'} exp(z_t[v'])      z_t = logits at position t (6400 numbers)
            #   loss   = -(1/|M|) · sum_{t in M} log p_t(token_{t+1})
            #   perplexity = exp(loss)
            # Shift by one: the logits at position t predict the token at position t+1. Cross-entropy is averaged
            # over every label that is not -100. This single line is the whole training objective of pretraining
            # and SFT. Example, tokens [<s>, The, cat, sat]: inputs <s>,The,cat are scored against The,cat,sat.
            # loss = -mean(log p(correct next token)); a loss of 2.94 means perplexity e^2.94 = 19, i.e. the model
            # is on average as unsure as if it picked among 19 equally likely tokens.
            x, y = logits[..., :-1, :].contiguous(), labels[..., 1:].contiguous()
            loss = F.cross_entropy(x.view(-1, x.size(-1)), y.view(-1), ignore_index=-100)
        return MoeCausalLMOutputWithPast(loss=loss, aux_loss=aux_loss, logits=logits, past_key_values=past_key_values, hidden_states=hidden_states)
    
    # https://github.com/jingyaogong/minimind/discussions/611
    @torch.inference_mode()
    # Autoregressive sampling loop: run the model, take the last position's logits, pick one token, append it, repeat
    # until eos or max_new_tokens. The KV cache means each step only processes the newest token.
    def generate(self, inputs=None, attention_mask=None, max_new_tokens=8192, temperature=0.85, top_p=0.85, top_k=50, eos_token_id=2, streamer=None, use_cache=True, num_return_sequences=1, do_sample=True, repetition_penalty=1.0, **kwargs):
        if do_sample and not 0 < temperature < math.inf: raise ValueError("Sampling temperature must be finite and positive")
        input_ids = kwargs.pop("input_ids", inputs).repeat(num_return_sequences, 1)
        attention_mask = attention_mask.repeat(num_return_sequences, 1) if attention_mask is not None else None
        past_key_values = kwargs.pop("past_key_values", None)
        finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        if streamer: streamer.put(input_ids.cpu())
        for _ in range(max_new_tokens):
            past_len = past_key_values[0][0].shape[1] if past_key_values else 0
            outputs = self.forward(input_ids[:, past_len:], attention_mask, past_key_values, use_cache=use_cache, **kwargs)
            attention_mask = torch.cat([attention_mask, attention_mask.new_ones(attention_mask.shape[0], 1)], -1) if attention_mask is not None else None
            # Sampling equations, applied in this order to the last position's logits z:
            #   temperature T:      z <- z / T                 (T < 1 sharpens, T > 1 flattens the distribution)
            #   repetition penalty r, for tokens already in the text:  z_v <- z_v / r if z_v > 0, else z_v · r
            #   top-k:              keep the k largest z_v, set the rest to -inf
            #   top-p:              keep the smallest set of most likely tokens whose probabilities sum to p
            #   next token ~ softmax(z)
            logits = outputs.logits[:, -1] / temperature if do_sample else outputs.logits[:, -1]
            # Repetition penalty: make tokens that already appeared less likely.
            if repetition_penalty != 1.0:
                for i in range(input_ids.shape[0]):
                    seen = torch.unique(input_ids[i]); score = logits[i, seen]; logits[i, seen] = torch.where(score > 0, score / repetition_penalty, score * repetition_penalty)
            # Top-k: keep only the k highest-scoring tokens.
            if do_sample and top_k > 0:
                logits[logits < torch.topk(logits, top_k)[0][..., -1, None]] = -float('inf')
            # Top-p (nucleus): keep the smallest set of tokens whose probabilities add up to top_p.
            if do_sample and top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                mask = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1) > top_p
                logits[mask.scatter(1, sorted_indices, F.pad(mask[..., :-1], (1, 0)))] = -float('inf')
            # Sample from the remaining distribution (or take the single best token when do_sample=False).
            next_token = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1) if do_sample else torch.argmax(logits, dim=-1, keepdim=True)
            # Sequences that already finished keep emitting eos so the batch stays rectangular.
            if eos_token_id is not None: next_token = torch.where(finished.unsqueeze(-1), next_token.new_full((next_token.shape[0], 1), eos_token_id), next_token)
            input_ids = torch.cat([input_ids, next_token], dim=-1)
            past_key_values = outputs.past_key_values if use_cache else None
            if streamer: streamer.put(next_token.cpu())
            if eos_token_id is not None:
                finished |= next_token.squeeze(-1).eq(eos_token_id)
                if finished.all(): break
        if streamer: streamer.end()
        if kwargs.get("return_kv"): return {'generated_ids': input_ids, 'past_kv': past_key_values}
        return input_ids
