# Vision stage 1: teach the projector to translate SigLIP image vectors into the language model's space.
# Starts from the text SFT model (out/llm/full_sft_768.pth); the language model stays frozen (--freeze_llm 2).
# Writes out/vision/pretrain_vlm_768.pth. Run from anywhere:   python trainer/vision/train_pretrain_vlm.py
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
# Work from the project root whatever folder the script was started from, because every default path is relative to
# it (dataset/vision, model, out/vision, checkpoints/vision). Relative paths you pass in flags are therefore relative to the
# project root too; absolute paths work from anywhere.
os.chdir(ROOT)

import argparse
import time
import warnings
import datasets
import torch
import torch.distributed as dist
from contextlib import nullcontext
from torch import optim, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoTokenizer
from model.vision import DeuVLM, VLMConfig
from dataset.vision.vision_dataset import VLMDataset
from trainer.common.trainer_utils import get_lr, Logger, is_main_process, init_distributed_mode, setup_seed, SkipBatchSampler, resolve_dtype
from trainer.vision.vision_utils import init_vlm_model, vlm_checkpoint, vlm_collate_fn
from trainer.common.train_monitor import TrainMonitor, token_accuracy, evaluate_lm, find_val_path, make_val_loader

warnings.filterwarnings('ignore')


def train_epoch(epoch, loader, iters, start_step=0, wandb=None):
    start_time = time.time()
    for step, (input_ids, labels, pixel_values) in enumerate(loader, start=start_step + 1):
        input_ids = input_ids.to(args.device)
        labels = labels.to(args.device)
        pixel_values = {k: v.to(args.device) for k, v in pixel_values.items()} if isinstance(pixel_values, dict) else pixel_values.to(args.device)
        lr = get_lr(epoch * iters + step, args.epochs * iters, args.learning_rate)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        with autocast_ctx:
            res = model(input_ids, labels=labels, pixel_values=pixel_values)
            loss = res.loss + res.aux_loss
            loss = loss / args.accumulation_steps

        scaler.scale(loss).backward()

        if step % args.accumulation_steps == 0 or step == iters:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

            scaler.step(optimizer)
            scaler.update()

            optimizer.zero_grad(set_to_none=True)

        if step % args.log_interval == 0 or step == iters:
            spend_time = time.time() - start_time
            current_loss = loss.item() * args.accumulation_steps
            current_aux_loss = res.aux_loss.item() if res.aux_loss is not None else 0.0
            current_logits_loss = current_loss - current_aux_loss
            current_lr = optimizer.param_groups[-1]['lr']
            eta_min = spend_time / max(step - start_step, 1) * (iters - step) // 60
            train_acc = token_accuracy(res.logits, labels)  # share of next tokens guessed right in this batch
            Logger(f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}), loss: {current_loss:.4f}, logits_loss: {current_logits_loss:.4f}, aux_loss: {current_aux_loss:.4f}, acc: {train_acc:.4f}, lr: {current_lr:.8f}, epoch_time: {eta_min:.1f}min')
            if wandb: wandb.log({"loss": current_loss, "logits_loss": current_logits_loss, "aux_loss": current_aux_loss, "acc": train_acc, "learning_rate": current_lr, "epoch_time": eta_min}, step=epoch * iters + step)

        # Every eval_interval steps and at the end of the epoch: loss / perplexity / accuracy on the validation rows.
        if val_loader is not None and (step % args.eval_interval == 0 or step == iters):
            val = evaluate_lm(model, val_loader, args.device, autocast_ctx, args.eval_batches)
            Logger(f'  validation: loss {val["loss"]:.4f}, ppl {val["ppl"]:.2f}, acc {val["acc"]:.4f} ({val["tokens"]:,} tokens)')
            if wandb: wandb.log(val, step=epoch * iters + step, split='val')

        if (step % args.save_interval == 0 or step == iters) and is_main_process():
            model.eval()
            moe_suffix = '_moe' if vlm_config.use_moe else ''
            ckp = f'{args.save_dir}/{args.save_weight}_{vlm_config.hidden_size}{moe_suffix}.pth'
            raw_model = model.module if isinstance(model, DistributedDataParallel) else model
            raw_model = getattr(raw_model, '_orig_mod', raw_model)
            state_dict = raw_model.state_dict()
            clean_state_dict = {
                key: value for key, value in state_dict.items() if not key.startswith('vision_encoder.')
            }
            clean_state_dict = {k: v.half().cpu() for k, v in clean_state_dict.items()}  # save in half precision and move to CPU
            torch.save(clean_state_dict, ckp)
            vlm_checkpoint(vlm_config, weight=args.save_weight, model=model, optimizer=optimizer, 
                         epoch=epoch, step=step, wandb=wandb, save_dir='checkpoints/vision', scaler=scaler)
            model.train()
            del state_dict, clean_state_dict

        del input_ids, labels, pixel_values, res, loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DeuModels-V Pretrain")
    parser.add_argument("--save_dir", type=str, default="out/vision", help="Model save directory")
    parser.add_argument('--save_weight', default='pretrain_vlm', type=str, help="Prefix of saved weights")
    parser.add_argument("--epochs", type=int, default=2, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="batch size")
    parser.add_argument("--learning_rate", type=float, default=4e-4, help="Initial learning rate")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="Training device")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="Mixed precision type")
    parser.add_argument("--num_workers", type=int, default=2, help="Number of data loader workers")
    parser.add_argument("--accumulation_steps", type=int, default=1, help="Gradient accumulation steps")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="Gradient clipping threshold")
    parser.add_argument("--log_interval", type=int, default=100, help="Logging interval")
    parser.add_argument("--save_interval", type=int, default=1000, help="Model save interval")
    parser.add_argument('--hidden_size', default=768, type=int, help="Hidden size")
    parser.add_argument('--num_hidden_layers', default=8, type=int, help="Number of hidden layers")
    parser.add_argument('--max_seq_len', default=450, type=int, help="Max truncation length for training")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="Use MoE architecture (0=no, 1=yes)")
    parser.add_argument("--data_path", type=str, default="dataset/vision/pretrain_i2t_en.parquet", help="Training data path")
    parser.add_argument('--from_weight', default='full_sft', type=str, help="Weights to train from; none = no initial weights")
    parser.add_argument('--from_dir', default='out/llm', type=str, help="Folder of --from_weight: out/llm for the text model, out/vision for earlier stages")
    parser.add_argument('--from_resume', default=0, type=int, choices=[0, 1], help="Auto-detect & resume training (0=no, 1=yes)")
    parser.add_argument('--freeze_llm', default=2, type=int, choices=[0, 1, 2], help="Freeze strategy (0 = fully trainable, 1 = freeze + unfreeze first/last layers, 2 = fully frozen, train proj only)")
    parser.add_argument("--use_compile", default=0, type=int, choices=[0, 1], help="Use torch.compile acceleration (0=no, 1=yes)")
    parser.add_argument("--use_wandb", action="store_true", help="Use wandb")
    # ---- monitoring (trainer/train_monitor.py): TensorBoard curves, view all projects with (from the project root): tensorboard --logdir logs/tensorboard ----
    parser.add_argument("--use_tb", default=1, type=int, choices=[0, 1], help="Log to TensorBoard under --tb_dir (0=no, 1=yes)")
    parser.add_argument("--tb_dir", type=str, default="logs/tensorboard/vision", help="TensorBoard log folder, logs/tensorboard/<project>/ (one sub-folder per run)")
    parser.add_argument("--eval_interval", type=int, default=500, help="Validate every N steps and at the end of each epoch; 0 = no validation")
    parser.add_argument("--eval_batches", type=int, default=50, help="Validation batches per evaluation (same rows every time); 0 = whole file")
    parser.add_argument("--val_data_path", type=str, default="", help="Validation file; '' = <data_path>_val next to the training file, 'none' = off")
    parser.add_argument("--wandb_project", type=str, default="DeuModels-V-Pretrain", help="wandb project name")
    args = parser.parse_args()

    # ========== 1. Init environment and random seed ==========
    local_rank = init_distributed_mode()
    if dist.is_initialized(): args.device = f"cuda:{local_rank}"
    setup_seed(42 + (dist.get_rank() if dist.is_initialized() else 0))
    
    # ========== 2. Configure dirs, model params, check ckp ==========
    os.makedirs(args.save_dir, exist_ok=True)
    vlm_config = VLMConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers, max_seq_len=args.max_seq_len, use_moe=bool(args.use_moe))
    ckp_data = vlm_checkpoint(vlm_config, weight=args.save_weight, save_dir='checkpoints/vision') if args.from_resume==1 else None
    
    # ========== 3. Set up mixed precision ==========
    device_type = "cuda" if "cuda" in args.device else "cpu"
    args.dtype = resolve_dtype(args.dtype, args.device)
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    autocast_ctx = nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast(dtype=dtype)
    
    # ========== 4. Configure wandb ==========
    wandb = None
    if args.use_wandb and is_main_process():
        import swanlab as wandb
        wandb_id = ckp_data.get('wandb_id') if ckp_data else None
        resume = 'must' if wandb_id else None
        wandb_run_name = f"DeuModels-V-Pretrain-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LearningRate-{args.learning_rate}"
        wandb.init(project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume)
    # ========== 4b. TensorBoard: train (and val) curves in <tb_dir>/<run>_<date-time>/; also forwards to SwanLab ==========
    # From here on "wandb" is the TrainMonitor: every existing "if wandb: wandb.log(...)" now writes to TensorBoard.
    if is_main_process() and (args.use_tb or wandb is not None):
        wandb = TrainMonitor(args.save_weight, args, log_root=args.tb_dir, resume=bool(ckp_data), swanlab=wandb, tensorboard=bool(args.use_tb))
    
    # ========== 5. Define model, data, optimizer ==========
    model, tokenizer, preprocess = init_vlm_model(vlm_config, from_weight=args.from_weight, from_dir=args.from_dir, device=args.device, freeze_llm=args.freeze_llm)
    train_ds = VLMDataset(args.data_path, tokenizer, preprocess=preprocess, image_special_token=vlm_config.image_special_token, image_token_len=vlm_config.image_token_len, max_length=vlm_config.max_seq_len)
    # Held-out validation rows (main process only; never trained on), scored every --eval_interval steps.
    val_path = find_val_path(args.data_path, args.val_data_path) if is_main_process() and args.eval_interval > 0 else None
    val_loader = make_val_loader(VLMDataset(val_path, tokenizer, preprocess=preprocess, image_special_token=vlm_config.image_special_token, image_token_len=vlm_config.image_token_len, max_length=vlm_config.max_seq_len), args.batch_size, collate_fn=vlm_collate_fn) if val_path else None
    Logger(f'Validation data: {val_path or "none (no validation)"}')
    train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
    scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype == 'float16'))
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.learning_rate)
    
    # ========== 6. Restore state from ckp ==========
    start_epoch, start_step = 0, 0
    if ckp_data:
        model.load_state_dict(ckp_data['model'], strict=False)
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
        loader = DataLoader(train_ds, batch_sampler=batch_sampler, num_workers=args.num_workers, pin_memory=True, collate_fn=vlm_collate_fn)
        if skip > 0: 
            Logger(f'Epoch [{epoch + 1}/{args.epochs}]: skipping first {start_step} steps, starting from step {start_step + 1}')
            train_epoch(epoch, loader, len(loader) + skip, start_step, wandb)
        else:
            train_epoch(epoch, loader, len(loader), 0, wandb)
    
    # ========== 9. Clean up distributed processes ==========
    if dist.is_initialized(): dist.destroy_process_group()
