import math, torch, torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN
from transformers import PreTrainedModel, GenerationMixin, PretrainedConfig
from transformers.modeling_outputs import MoeCausalLMOutputWithPast

class DeuConfig(PretrainedConfig):
    model_type = "deumodel"
    def __init__(self, hidden_size=768, num_hidden_layers=8, use_moe=False, **kwargs):
        super().__init__(**kwargs)
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.use_moe = use_moe
        # Dropout randomly zeroes activations during training (regularisation). 0.0 = off, usual for small LMs that
        # see each token only once or twice (they underfit rather than overfit).
        self.dropout = kwargs.get("dropout", 0.0)
        # vocab_size must equal the tokenizer's size (6400). bos/eos are the ids of <|im_start|> (1) and
        # <|im_end|> (2): generation stops when the model writes eos.
        self.vocab_size = kwargs.get("vocab_size", 6400)
        self.bos_token_id = kwargs.get("bos_token_id", 1)
        self.eos_token_id = kwargs.get("eos_token_id", 2)
        # flash_attn: use PyTorch's fused scaled_dot_product_attention kernel (faster, less memory) when possible.
        self.flash_attn = kwargs.get("flash_attn", True)
        # 8 query heads but only 4 key/value heads = Grouped-Query Attention (GQA): pairs of query heads share one K/V
        # head, which halves the KV cache during generation at almost no quality cost.
        self.num_attention_heads = kwargs.get("num_attention_heads", 8)
        self.num_key_value_heads = kwargs.get("num_key_value_heads", 4)
        # head_dim = 768 / 8 = 96 numbers per attention head.
        self.head_dim = kwargs.get("head_dim", self.hidden_size // self.num_attention_heads)
        # SiLU (x * sigmoid(x)) is the activation inside the feed-forward 'SwiGLU' block.
        self.hidden_act = kwargs.get("hidden_act", 'silu')
        # Width of the feed-forward layer: about pi * hidden_size, rounded up to a multiple of 64 (768 -> 2432).
        self.intermediate_size = kwargs.get("intermediate_size", math.ceil(hidden_size * math.pi / 64) * 64)
        # Longest position the rotary position tables are precomputed for.
        self.max_position_embeddings = kwargs.get("max_position_embeddings", 32768)
        self.rms_norm_eps = kwargs.get("rms_norm_eps", 1e-6)
        # rope_theta: base of the rotary position frequencies. A large base (1e6) makes the slowest rotations very
        # slow, so even tokens thousands of positions apart still get distinguishable angles (long contexts).
        self.rope_theta = kwargs.get("rope_theta", 1e6)
        # Tied embeddings: the input embedding table and the output projection (lm_head) share one matrix
        # (V x H = 6400 x 768 = 4.9M parameters saved).
        self.tie_word_embeddings = kwargs.get("tie_word_embeddings", True)
        # Optional YaRN scaling: stretches the rotary frequencies at inference time so a model trained on short
        # texts can read ~16x longer ones. Only enabled with --inference_rope_scaling in eval scripts.
        self.inference_rope_scaling = kwargs.get("inference_rope_scaling", False)
        self.rope_scaling = {
            "beta_fast": 32,
            "beta_slow": 1,
            "factor": 16,
            "original_max_position_embeddings": 2048,
            "attention_factor": 1.0,
            "type": "yarn"
        } if self.inference_rope_scaling else None
        ### MoE specific configs (ignored if use_moe = False)
        # Mixture-of-Experts: instead of one feed-forward block per layer there are num_experts of them, and a small
        # 'router' picks num_experts_per_tok of them for every token. More total parameters, the same compute per
        # token.
        self.num_experts = kwargs.get("num_experts", 4)
        self.num_experts_per_tok = kwargs.get("num_experts_per_tok", 1)
        self.moe_intermediate_size = kwargs.get("moe_intermediate_size", self.intermediate_size)
        self.norm_topk_prob = kwargs.get("norm_topk_prob", True)
        # Weight of the load-balancing loss that stops the router from sending every token to the same expert.
        self.router_aux_loss_coef = kwargs.get("router_aux_loss_coef", 5e-4)

# #########################################################################################################
#                                     DeuModels Model
# #########################################################################################################
# RMSNorm rescales each token's vector to unit root-mean-square, then multiplies by a learned per-channel weight.
# Cheaper than LayerNorm (no mean subtraction) and keeps activations at a stable size through deep networks.
#   y = weight * x / sqrt(mean(x^2) + eps)
#   example (4 channels, weight = 1): x = [2, -2, 2, -2] -> mean(x^2) = 4 -> rms = 2 -> y = [1, -1, 1, -1]
# The residual stream keeps growing as layers add to it; normalising the INPUT of every sub-layer means each
# sub-layer always sees numbers of a familiar size.
