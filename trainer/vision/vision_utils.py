"""Training helpers that only the vision model needs. Everything shared with the text model (Logger, get_lr,
setup_seed, init_distributed_mode, SkipBatchSampler, ...) comes from trainer/common/trainer_utils.py."""
import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoTokenizer
from model.vision import DeuVLM
from trainer.common.trainer_utils import Logger


# Like trainer_utils.get_model_params, but the frozen SigLIP encoder (93M) is left out of the count.
def get_model_params(model, config, ignore_patterns=('vision_encoder',)):
    def should_count(n): return not any(p in n for p in ignore_patterns)
    total = sum(p.numel() for n, p in model.named_parameters() if should_count(n)) / 1e6
    n_routed = getattr(config, 'n_routed_experts', getattr(config, 'num_experts', 0))
    n_active = getattr(config, 'num_experts_per_tok', 0)
    n_shared = getattr(config, 'n_shared_experts', 0)
    expert = sum(p.numel() for n, p in model.named_parameters() if 'mlp.experts.0.' in n and should_count(n)) / 1e6
    shared_expert = sum(p.numel() for n, p in model.named_parameters() if 'mlp.shared_experts.0.' in n and should_count(n)) / 1e6
    base = total - (expert * n_routed) - (shared_expert * n_shared)
    active = base + (expert * n_active) + (shared_expert * n_shared)
    if active < total: Logger(f'Model Params: {total:.2f}M-A{active:.2f}M')
    else: Logger(f'Model Params: {total:.2f}M')


# Build DeuVLM, load <from_dir>/<from_weight>_<hidden>[_moe].pth and choose what trains:
#   freeze_llm 0 = the whole language model + projector, 1 = projector + first and last layer, 2 = projector only.
# The SigLIP encoder is always frozen. Pretrain starts from the text SFT model (out/llm/full_sft_768.pth),
# SFT from the vision pretrain result (out/vision/pretrain_vlm_768.pth).
def init_vlm_model(vlm_config, from_weight='pretrain_vlm', tokenizer_path='model',
                   vision_model_path='model/pretrained/siglip2-base-p32-256-ve', from_dir='out/vision', device='cuda', freeze_llm=0):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    model = DeuVLM(vlm_config, vision_model_path=vision_model_path)
    if model.vision_encoder is None:
        raise SystemExit(f'vision encoder not found in {vision_model_path}')

    if from_weight != 'none':
        moe_suffix = '_moe' if vlm_config.use_moe else ''
        weight_path = f'{from_dir}/{from_weight}_{vlm_config.hidden_size}{moe_suffix}.pth'
        weights = torch.load(weight_path, map_location=device)
        model.load_state_dict(weights, strict=False)
        Logger(f'Loaded weights: {weight_path}')

    # 1. Freeze everything, only enable vision_proj grads
    for name, param in model.named_parameters():
        if 'vision_proj' not in name:
            param.requires_grad = False
    # 2. Unfreeze according to the strategy
    if freeze_llm == 0:
        for name, param in model.named_parameters():
            if 'vision_encoder' not in name:
                param.requires_grad = True
    elif freeze_llm == 1:
        last_idx = vlm_config.num_hidden_layers - 1
        for name, param in model.model.named_parameters():
            if 'layers.0.' in name or f'layers.{last_idx}.' in name:
                param.requires_grad = True

    get_model_params(model, vlm_config)
    Logger(f'Trainable Params: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.3f}M')
    return model.to(device), tokenizer, model.processor


# Save (model given) or load (model=None) the full resume state, like trainer_utils.lm_checkpoint. The frozen
# vision encoder is not saved: it is reloaded from model/pretrained. Also writes the light fp16 weights file
# <save_dir>/<weight>_<hidden>.pth next to the resume file.
def vlm_checkpoint(vlm_config, weight='pretrain_vlm', model=None, optimizer=None, epoch=0, step=0, wandb=None, save_dir='checkpoints/vision', **kwargs):
    os.makedirs(save_dir, exist_ok=True)
    moe_path = '_moe' if vlm_config.use_moe else ''
    ckp_path = f'{save_dir}/{weight}_{vlm_config.hidden_size}{moe_path}.pth'
    resume_path = f'{save_dir}/{weight}_{vlm_config.hidden_size}{moe_path}_resume.pth'

    if model is not None:
        raw_model = model.module if isinstance(model, DistributedDataParallel) else model
        raw_model = getattr(raw_model, '_orig_mod', raw_model)
        state_dict = {k: v.cpu() for k, v in raw_model.state_dict().items() if not k.startswith('vision_encoder.')}
        ckp_tmp = ckp_path + '.tmp'
        torch.save({k: v.half() for k, v in state_dict.items()}, ckp_tmp)
        os.replace(ckp_tmp, ckp_path)

        wandb_id = None
        if wandb:
            if hasattr(wandb, 'get_run'):
                run = wandb.get_run()
                wandb_id = getattr(run, 'id', None) if run else None
            else:
                wandb_id = getattr(wandb, 'id', None)
        resume_data = {'model': state_dict, 'optimizer': optimizer.state_dict(), 'epoch': epoch, 'step': step,
                       'world_size': dist.get_world_size() if dist.is_initialized() else 1, 'wandb_id': wandb_id}
        for key, value in kwargs.items():
            if value is not None:
                if hasattr(value, 'state_dict'):
                    raw_value = value.module if isinstance(value, DistributedDataParallel) else value
                    raw_value = getattr(raw_value, '_orig_mod', raw_value)
                    resume_data[key] = raw_value.state_dict()
                else:
                    resume_data[key] = value
        # Write to a temp file and rename, so a crash while saving never leaves a half-written checkpoint.
        resume_tmp = resume_path + '.tmp'
        torch.save(resume_data, resume_tmp)
        os.replace(resume_tmp, resume_path)
        del state_dict, resume_data
        torch.cuda.empty_cache()
    else:  # load mode
        if os.path.exists(resume_path):
            ckp_data = torch.load(resume_path, map_location='cpu')
            saved_ws = ckp_data.get('world_size', 1)
            current_ws = dist.get_world_size() if dist.is_initialized() else 1
            if saved_ws != current_ws:
                ckp_data['step'] = ckp_data['step'] * saved_ws // current_ws
                Logger(f'GPU count changed ({saved_ws}→{current_ws}), step auto-converted to {ckp_data["step"]}')
            return ckp_data
        return None


# Stack a batch of (input_ids, labels, pixel_values); pixel_values may be a dict of tensors (SigLIP2 processor).
def vlm_collate_fn(batch):
    input_ids = torch.stack([b[0] for b in batch])
    labels = torch.stack([b[1] for b in batch])
    pixel_data = [b[2] for b in batch]
    if hasattr(pixel_data[0], 'keys'):
        pixel_values = {k: torch.stack([d[k] for d in pixel_data]) for k in pixel_data[0].keys()}
    else:
        pixel_values = torch.stack(pixel_data)
    return input_ids, labels, pixel_values
