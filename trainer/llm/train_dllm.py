import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
# Work from this script's folder (trainer/) whatever folder it was started from, because every default path is
# relative to the project root (dataset/llm, model, out/llm, checkpoints/llm). Relative paths you pass in flags are therefore
# relative to trainer/ too; absolute paths work from anywhere.
os.chdir(ROOT)

import argparse
import time
import warnings
import torch
import torch.distributed as dist
from contextlib import nullcontext
from torch import optim
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from model.dllm import DeuModelsDLLMConfig, DeuModelsForMaskedDiffusion
from dataset.llm.lm_dataset import SFTDataset
from trainer.common.trainer_utils import get_lr, Logger, is_main_process, lm_checkpoint, init_distributed_mode, setup_seed, SkipBatchSampler
from trainer.common.train_monitor import TrainMonitor
from transformers import AutoTokenizer

warnings.filterwarnings('ignore')


def freeze_all_except_qk(model):
    total_params = 0
    trainable_params = 0
    for param in model.parameters():
        total_params += param.numel()
        param.requires_grad = False
    for name, param in model.named_parameters():
        if 'q_proj' in name or 'k_proj' in name:
            param.requires_grad = True
            trainable_params += param.numel()
    Logger(f'[QK] Total params: {total_params:,} | Trainable params: {trainable_params:,}')
    Logger(f'[QK] Trainable param ratio: {trainable_params/total_params*100:.2f}%')
    return trainable_params


def init_model_dllm(config, from_weight, device):
    tokenizer = AutoTokenizer.from_pretrained('model', local_files_only=True)
    model = DeuModelsForMaskedDiffusion(config)
    if from_weight and from_weight != 'none':
        moe_suffix = '_moe' if config.use_moe else ''
        ckp = f'out/llm/{from_weight}_{config.hidden_size}{moe_suffix}.pth'
        if os.path.exists(ckp):
            state_dict = torch.load(ckp, map_location=device)
            model.load_state_dict(state_dict, strict=False)
            Logger(f'[DLLM] Loading weights from {ckp}')
        else:
            raise FileNotFoundError(f'[DLLM] Weights not found: {ckp}, please check the from_weight argument')
    return model.to(device), tokenizer


def train_epoch(epoch, loader, iters, start_step=0, wandb=None):
    start_time = time.time()
    last_step = start_step
    for step, (X, Y) in enumerate(loader, start=start_step + 1):
        X = X.to(args.device)
        Y = Y.to(args.device)
        loss_mask = (Y != -100)
        last_step = step
        lr = get_lr(epoch * iters + step, args.epochs * iters, args.learning_rate)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        with autocast_ctx:
            t = torch.rand(X.shape[0], device=args.device)
            base_model = model.module if isinstance(model, DistributedDataParallel) else model
            noisy_X, corruption_mask, p_mask = base_model.add_noise_to_tokens(X, t, pad_token_id=tokenizer.pad_token_id)
            
            corruption_mask = corruption_mask & loss_mask
            noisy_X = torch.where(loss_mask, noisy_X, X)
            
            attention_mask = (X != tokenizer.pad_token_id).long()
            res = model(input_ids=noisy_X, attention_mask=attention_mask, labels=X, corruption_mask=corruption_mask, p_mask=p_mask, n_valid=loss_mask.sum())
            loss = res.loss / args.accumulation_steps

        scaler.scale(loss).backward()

        if step % args.accumulation_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

            scaler.step(optimizer)
            scaler.update()

            optimizer.zero_grad(set_to_none=True)

        if step % args.log_interval == 0 or step == iters:
            spend_time = time.time() - start_time
            current_loss = loss.item() * args.accumulation_steps
            current_lr = optimizer.param_groups[-1]['lr']
            eta_min = spend_time / max(step - start_step, 1) * (iters - step) // 60
            mask_ratio = corruption_mask.float().mean().item()
            Logger(f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}), loss: {current_loss:.4f}, mask_ratio: {mask_ratio:.2f}, lr: {current_lr:.8f}, epoch_time: {eta_min:.1f}min')
            if wandb: wandb.log({"loss": current_loss, "mask_ratio": mask_ratio, "learning_rate": current_lr, "epoch_time": eta_min}, step=epoch * iters + step)

        if (step % args.save_interval == 0 or step == iters) and is_main_process():
            model.eval()
            moe_suffix = '_moe' if lm_config.use_moe else ''
            ckp = f'{args.save_dir}/{args.save_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
            raw_model = model.module if isinstance(model, DistributedDataParallel) else model
            raw_model = getattr(raw_model, '_orig_mod', raw_model)
            state_dict = raw_model.state_dict()
            torch.save({k: v.half().cpu() for k, v in state_dict.items()}, ckp)
            lm_checkpoint(lm_config, weight=args.save_weight, model=model, optimizer=optimizer,
                         epoch=epoch, step=step, wandb=wandb, save_dir='checkpoints/llm', scaler=scaler)
            model.train()
            del state_dict

        del X, Y, noisy_X, corruption_mask, p_mask, res, loss

    if last_step > start_step and last_step % args.accumulation_steps != 0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DeuModels DLLM Full SFT")
    parser.add_argument("--save_dir", type=str, default="out/llm", help="Model save directory")
    parser.add_argument('--save_weight', default='dllm', type=str, help="Prefix of saved weights")
    parser.add_argument("--epochs", type=int, default=5, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="batch size")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Initial learning rate")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="Training device")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="Mixed precision type")
    parser.add_argument("--num_workers", type=int, default=8, help="Number of data loader workers")
    parser.add_argument("--accumulation_steps", type=int, default=1, help="Gradient accumulation steps")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="Gradient clipping threshold")
    parser.add_argument("--log_interval", type=int, default=100, help="Logging interval")
    parser.add_argument("--save_interval", type=int, default=1000, help="Model save interval")
    parser.add_argument('--hidden_size', default=768, type=int, help="Hidden size")
    parser.add_argument('--num_hidden_layers', default=8, type=int, help="Number of hidden layers")
    parser.add_argument('--max_seq_len', default=768, type=int, help="Max truncation length for training")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="Use MoE architecture (0=no, 1=yes)")
    parser.add_argument("--data_path", type=str, default="dataset/llm/sft_en.jsonl", help="Training data path")
    parser.add_argument('--from_weight', default='full_sft', type=str, help="AR weights to initialize from; none = train from scratch")
    parser.add_argument('--from_resume', default=0, type=int, choices=[0, 1], help="Auto-detect & resume training (0=no, 1=yes)")
    parser.add_argument("--use_wandb", action="store_true", help="Use wandb")
    # ---- monitoring (trainer/train_monitor.py): TensorBoard curves, view all projects with (from llm/): tensorboard --logdir logs/tensorboard ----
    parser.add_argument("--use_tb", default=1, type=int, choices=[0, 1], help="Log to TensorBoard under --tb_dir (0=no, 1=yes)")
    parser.add_argument("--tb_dir", type=str, default="logs/tensorboard/llm", help="TensorBoard log folder, llm/logs/tensorboard/<project>/ (one sub-folder per run)")
    parser.add_argument("--wandb_project", type=str, default="DeuModels-DLLM-SFT", help="wandb project name")
    parser.add_argument("--use_compile", default=0, type=int, choices=[0, 1], help="Use torch.compile acceleration (0=no, 1=yes)")
    parser.add_argument("--train_qk_only", default=0, type=int, choices=[0, 1], help="Train only q_proj and k_proj (0=no, 1=yes)")
    args = parser.parse_args()

    # ========== 1. Init environment and random seed ==========
    local_rank = init_distributed_mode()
    if dist.is_initialized(): args.device = f"cuda:{local_rank}"
    setup_seed(42 + (dist.get_rank() if dist.is_initialized() else 0))
    
    # ========== 2. Configure dirs, model params, check ckp ==========
    os.makedirs(args.save_dir, exist_ok=True)
    lm_config = DeuModelsDLLMConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers, use_moe=bool(args.use_moe))
    ckp_data = lm_checkpoint(lm_config, weight=args.save_weight, save_dir='checkpoints/llm') if args.from_resume == 1 else None
    
    # ========== 3. Set up mixed precision ==========
    device_type = "cuda" if "cuda" in args.device else "cpu"
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    autocast_ctx = nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast(dtype=dtype)
    
    # ========== 4. Configure wandb ==========
    wandb = None
    if args.use_wandb and is_main_process():
        import swanlab as wandb
        wandb_id = ckp_data.get('wandb_id') if ckp_data else None
        resume = 'must' if wandb_id else None
        wandb_run_name = f"DeuModels-DLLM-SFT-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LearningRate-{args.learning_rate}"
        wandb.init(project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume)
    # ========== 4b. TensorBoard: train (and val) curves in <tb_dir>/<run>_<date-time>/; also forwards to SwanLab ==========
    # From here on "wandb" is the TrainMonitor: every existing "if wandb: wandb.log(...)" now writes to TensorBoard.
    if is_main_process() and (args.use_tb or wandb is not None):
        wandb = TrainMonitor(args.save_weight, args, log_root=args.tb_dir, resume=bool(ckp_data), swanlab=wandb, tensorboard=bool(args.use_tb))
    
    # ========== 5. Define model, data, optimizer ==========
    model, tokenizer = init_model_dllm(lm_config, args.from_weight, device=args.device)
    if args.train_qk_only:
        freeze_all_except_qk(model)
    train_ds = SFTDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
    train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
    scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype == 'float16'))
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)
    
    # ========== 6. Restore state from ckp ==========
    start_epoch, start_step = 0, 0
    if ckp_data:
        model.load_state_dict(ckp_data['model'])
        optimizer.load_state_dict(ckp_data['optimizer'])
        scaler.load_state_dict(ckp_data['scaler'])
        start_epoch = ckp_data['epoch']
        start_step = ckp_data.get('step', 0)
    
    # ========== 7. Compile and distributed wrapping ==========
    if args.use_compile == 1:
        model = torch.compile(model)
        Logger('torch.compile enabled')
    if dist.is_initialized():
        model._ddp_params_and_buffers_to_ignore = {"freqs_cos", "freqs_sin"}
        model = DistributedDataParallel(model, device_ids=[local_rank])
    
    # ========== 8. Start training ==========
    for epoch in range(start_epoch, args.epochs):
        train_sampler and train_sampler.set_epoch(epoch)
        setup_seed(42 + epoch); indices = torch.randperm(len(train_ds)).tolist()
        skip = start_step if (epoch == start_epoch and start_step > 0) else 0
        batch_sampler = SkipBatchSampler(train_sampler or indices, args.batch_size, skip)
        loader = DataLoader(train_ds, batch_sampler=batch_sampler, num_workers=args.num_workers, pin_memory=True)
        if skip > 0:
            Logger(f'Epoch [{epoch + 1}/{args.epochs}]: skipping first {start_step} steps, starting from step {start_step + 1}')
            train_epoch(epoch, loader, len(loader) + skip, start_step, wandb)
        else:
            train_epoch(epoch, loader, len(loader), 0, wandb)
    
    # ========== 9. Clean up distributed processes ==========
    if dist.is_initialized(): dist.destroy_process_group()
