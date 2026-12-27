# LoRA (Low-Rank Adaptation): fine-tune a big frozen weight matrix W by learning a small correction B @ A instead.
# For a layer y = W x, LoRA computes y = W x + scaling * B(A(x)), where A is [rank x in] and B is [out x rank].
# With rank 16 and a 768x768 layer that is 2 * 16 * 768 = 24.6k trainable numbers instead of 590k, which is why a LoRA
# checkpoint is under 1 MB. Only the LoRA weights are trained and saved; the base model file is left untouched.
import torch
from torch import optim, nn


# Define the LoRA network structure
# LoRA equation, for a frozen weight W [out x in] and an input x:
#   y = W x + (α / r) · B A x                A: [r x in], B: [out x r], r = rank, α = lora_alpha (default α = r)
# Only A and B are trained. B starts at zero, so at step 0 the adapted model equals the original one.
# Trainable numbers per layer: r · (in + out) instead of in · out.
class LoRA(nn.Module):
    def __init__(self, in_features, out_features, rank, lora_alpha=None):
        super().__init__()
        self.rank = rank  # LoRA rank, controls the size of the low-rank matrices
        # scaling = alpha / rank: how strongly the correction is applied. With lora_alpha unset it is 1.0.
        scaling = (rank if lora_alpha is None else lora_alpha) / rank
        self.register_buffer("scaling", torch.tensor(scaling, dtype=torch.float32))
        self.A = nn.Linear(in_features, rank, bias=False)  # low-rank matrix A
        self.B = nn.Linear(rank, out_features, bias=False)  # low-rank matrix B
        # Matrix A: Gaussian init
        self.A.weight.data.normal_(mean=0.0, std=0.02)
        # B starts at zero, so B(A(x)) = 0 at the start: the model behaves exactly like the base model before training
        # and the correction grows gradually.
        # Matrix B: zero init
        self.B.weight.data.zero_()

    def forward(self, x):
        return self.B(self.A(x)) * self.scaling


# Attach a LoRA module to every SQUARE nn.Linear (in_features == out_features). In DeuModels that is q_proj and
# o_proj of every attention layer (768 -> 768); k_proj / v_proj (768 -> 384) and the feed-forward layers are not
# square and get none. The layer's forward is wrapped so it returns original(x) + lora(x).
def apply_lora(model, rank=16, lora_alpha=None):
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and module.in_features == module.out_features:
            lora = LoRA(module.in_features, module.out_features, rank=rank, lora_alpha=lora_alpha).to(model.device)
            setattr(module, "lora", lora)
            original_forward = module.forward

            # explicit binding
            # Default arguments bind THIS layer's original forward and lora module at definition time; without them
            # every
            # closure would point at the last layer of the loop.
            def forward_with_lora(x, layer1=original_forward, layer2=lora):
                return layer1(x) + layer2(x)

            module.forward = forward_with_lora


# Load LoRA weights saved by save_lora into a model that already went through apply_lora (same rank).
def load_lora(model, path):
    state_dict = torch.load(path, map_location=model.device)
    # Strip the 'module.' prefix that DistributedDataParallel adds to parameter names.
    state_dict = {(k[7:] if k.startswith('module.') else k): v for k, v in state_dict.items()}

    for name, module in model.named_modules():
        if hasattr(module, 'lora'):
            lora_state = {k.replace(f'{name}.lora.', ''): v for k, v in state_dict.items() if f'{name}.lora.' in k}
            module.lora.load_state_dict(lora_state, strict=False)


# Save only the LoRA A/B weights (fp16), not the frozen base model.
def save_lora(model, path):
    # torch.compile wraps the model; _orig_mod is the real model underneath.
    raw_model = getattr(model, '_orig_mod', model)
    state_dict = {}
    for name, module in raw_model.named_modules():
        if hasattr(module, 'lora'):
            clean_name = name[7:] if name.startswith("module.") else name
            lora_state = {f'{clean_name}.lora.{k}': v.cpu().half() if k.endswith('.weight') else v.cpu().float()
                          for k, v in module.lora.state_dict().items()}
            state_dict.update(lora_state)
    torch.save(state_dict, path)


# Bake the LoRA correction into the base weights (W' = W + scaling * B @ A) and save a normal checkpoint that needs
# no LoRA code at load time (used by scripts/convert_model.py).
def merge_lora(model, lora_path, save_path):
    load_lora(model, lora_path)
    raw_model = getattr(model, '_orig_mod', model)
    state_dict = {k: v.cpu().half() for k, v in raw_model.state_dict().items() if '.lora.' not in k}
    for name, module in raw_model.named_modules():
        if isinstance(module, nn.Linear) and '.lora.' not in name:
            state_dict[f'{name}.weight'] = module.weight.data.clone().cpu().float()
            if hasattr(module, 'lora'):
                delta = (module.lora.B.weight.data.float() @ module.lora.A.weight.data.float()) * module.lora.scaling.float()
                state_dict[f'{name}.weight'] += delta.cpu()
            state_dict[f'{name}.weight'] = state_dict[f'{name}.weight'].half()
    torch.save(state_dict, save_path)
