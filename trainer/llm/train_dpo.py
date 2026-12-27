# DPO (Direct Preference Optimization), an optional Step 5. Starts from out/full_sft_768.pth and learns from pairs of
# answers to the same prompt (dataset/dpo_en.jsonl: 'chosen' = better, 'rejected' = worse). No reward model is needed:
#   margin = [log p(chosen) - log p(rejected)] under the model being trained
#          - [log p(chosen) - log p(rejected)] under a frozen copy of the starting model (the 'reference')
#   loss   = -log(sigmoid(beta * margin))
# The loss falls when the model prefers the chosen answer MORE than the reference did; comparing against the reference
# keeps it from simply making every answer unlikely or drifting far from what SFT taught. Writes out/dpo_768.pth.
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
# Work from this script's folder (trainer/) whatever folder it was started from, because every default path is
# relative to the project root (dataset/llm, model, out/llm, checkpoints/llm). Relative paths you pass in flags are therefore
# relative to trainer/ too; absolute paths work from anywhere.
os.chdir(ROOT)

import datasets  # noqa: F401  # Windows pyarrow/torch DLL conflict workaround (issue #771)
import argparse
import time
import warnings
import torch
import torch.nn.functional as F
import torch.distributed as dist
from contextlib import nullcontext
from torch import optim
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from model.llm import DeuConfig
from dataset.llm.lm_dataset import DPODataset
from trainer.common.trainer_utils import get_lr, Logger, is_main_process, lm_checkpoint, init_distributed_mode, setup_seed, init_model, SkipBatchSampler, resolve_dtype
from trainer.common.train_monitor import TrainMonitor, find_val_path, make_val_loader, unwrap

warnings.filterwarnings('ignore')


# log p(token) of the TRUE next token at every position: pick it out of the full log-softmax over the vocabulary.
def logits_to_log_probs(logits, labels):
    # logits shape: (batch_size, seq_len, vocab_size)
    # labels shape: (batch_size, seq_len)
    # log_probs shape: (batch_size, seq_len)
    log_probs = F.log_softmax(logits, dim=2)
    log_probs_per_token = torch.gather(log_probs, dim=2, index=labels.unsqueeze(2)).squeeze(-1)
    return log_probs_per_token


# Inputs are per-token log-probs for a batch whose first half is chosen answers and second half rejected answers.
# mask keeps only assistant tokens, so summing gives log p(whole answer | prompt).
def dpo_loss(ref_log_probs, policy_log_probs, mask, beta):
    # ref_log_probs and policy_log_probs both have shape: (batch_size, seq_len)
    ref_log_probs = (ref_log_probs * mask).sum(dim=1)
    policy_log_probs = (policy_log_probs * mask).sum(dim=1)

    # Split chosen and rejected data
    batch_size = ref_log_probs.shape[0]
    chosen_ref_log_probs = ref_log_probs[:batch_size // 2]
    reject_ref_log_probs = ref_log_probs[batch_size // 2:]
    chosen_policy_log_probs = policy_log_probs[:batch_size // 2]
    reject_policy_log_probs = policy_log_probs[batch_size // 2:]

    # How much more the trained model ('policy') likes chosen over rejected ...
    pi_logratios = chosen_policy_log_probs - reject_policy_log_probs
    # ... and how much the frozen reference model did.
    ref_logratios = chosen_ref_log_probs - reject_ref_log_probs
    logits = pi_logratios - ref_logratios
    # beta scales the margin: a larger beta pushes harder on preferences but lets the model move further from the
    # reference. -logsigmoid is near 0 for a large positive margin and grows linearly for a negative one.
    loss = -F.logsigmoid(beta * logits)
    return loss.mean()


def dpo_reward_stats(ref_log_probs, policy_log_probs, mask, beta):
    """Accuracy of DPO = "reward accuracy": the share of pairs where the model's implicit reward
    beta * (log p_model - log p_ref) summed over the answer is higher for the chosen answer than for the rejected one.
    It starts at 0 (model == reference, every margin is exactly 0) and should climb well above 0.5. The margin is the
    average reward gap chosen - rejected (bigger = clearer preference)."""
    rewards = beta * ((policy_log_probs - ref_log_probs) * mask).sum(dim=1)
    half = rewards.shape[0] // 2
    margin = rewards[:half] - rewards[half:]
    return (margin > 0).float().mean().item(), margin.mean().item()


@torch.no_grad()
def evaluate_dpo(model, ref_model, loader, beta, max_batches=0):
    """DPO loss, reward accuracy and margin on held-out preference pairs (same batches every time)."""
    net = unwrap(model)
    net.eval()
    loss_sum, acc_sum, margin_sum, n = 0.0, 0.0, 0.0, 0
    for i, batch in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        x = torch.cat([batch['x_chosen'], batch['x_rejected']], dim=0).to(args.device)
        y = torch.cat([batch['y_chosen'], batch['y_rejected']], dim=0).to(args.device)
        mask = torch.cat([batch['mask_chosen'], batch['mask_rejected']], dim=0).to(args.device)
        with autocast_ctx:
            ref_log_probs = logits_to_log_probs(ref_model(x).logits, y)
            policy_log_probs = logits_to_log_probs(net(x).logits, y)
        acc, margin = dpo_reward_stats(ref_log_probs, policy_log_probs, mask, beta)
        pairs = batch['x_chosen'].size(0)
        loss_sum += dpo_loss(ref_log_probs, policy_log_probs, mask, beta).item() * pairs
        acc_sum, margin_sum, n = acc_sum + acc * pairs, margin_sum + margin * pairs, n + pairs
    net.train()
    return {'loss': loss_sum / n, 'reward_acc': acc_sum / n, 'reward_margin': margin_sum / n, 'pairs': n} if n else {}


def train_epoch(epoch, loader, iters, ref_model, lm_config, start_step=0, wandb=None, beta=0.1):
    start_time = time.time()

    for step, batch in enumerate(loader, start=start_step + 1):
        x_chosen = batch['x_chosen'].to(args.device)
        x_rejected = batch['x_rejected'].to(args.device)
        y_chosen = batch['y_chosen'].to(args.device)
        y_rejected = batch['y_rejected'].to(args.device)
        mask_chosen = batch['mask_chosen'].to(args.device)
        mask_rejected = batch['mask_rejected'].to(args.device)
        # Stack chosen and rejected into one batch so both go through the model in a single forward pass.
        x = torch.cat([x_chosen, x_rejected], dim=0)
        y = torch.cat([y_chosen, y_rejected], dim=0)
        mask = torch.cat([mask_chosen, mask_rejected], dim=0)

        lr = get_lr(epoch * iters + step, args.epochs * iters, args.learning_rate, args.warmup_ratio)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        with autocast_ctx:
            # The reference model only provides numbers to compare against: no gradients, never updated.
            with torch.no_grad():
                ref_outputs = ref_model(x)
                ref_logits = ref_outputs.logits
            ref_log_probs = logits_to_log_probs(ref_logits, y)
            
            outputs = model(x)
            logits = outputs.logits
            policy_log_probs = logits_to_log_probs(logits, y)
            
            dpo_loss_val = dpo_loss(ref_log_probs, policy_log_probs, mask, beta=beta)
            loss = dpo_loss_val + outputs.aux_loss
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
            current_dpo_loss = dpo_loss_val.item()
            current_aux_loss = outputs.aux_loss.item()
            current_lr = optimizer.param_groups[-1]['lr']
            eta_min = spend_time / max(step - start_step, 1) * (iters - step) // 60
            
            train_acc, train_margin = dpo_reward_stats(ref_log_probs, policy_log_probs, mask, beta)
            Logger(f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}), loss: {current_loss:.4f}, dpo_loss: {current_dpo_loss:.4f}, aux_loss: {current_aux_loss:.4f}, reward_acc: {train_acc:.4f}, learning_rate: {current_lr:.8f}, epoch_time: {eta_min:.3f}min')
            
            if wandb: wandb.log({"loss": current_loss, "dpo_loss": current_dpo_loss, "aux_loss": current_aux_loss, "reward_acc": train_acc, "reward_margin": train_margin, "learning_rate": current_lr, "epoch_time": eta_min}, step=epoch * iters + step)

        # Every eval_interval steps and at the end of the epoch: DPO loss and reward accuracy on held-out pairs.
        if val_loader is not None and (step % args.eval_interval == 0 or step == iters):
            val = evaluate_dpo(model, ref_model, val_loader, beta, args.eval_batches)
            Logger(f'  validation: dpo_loss {val["loss"]:.4f}, reward_acc {val["reward_acc"]:.4f}, margin {val["reward_margin"]:.4f} ({val["pairs"]:,} pairs)')
            if wandb: wandb.log(val, step=epoch * iters + step, split='val')

        if (step % args.save_interval == 0 or step == iters) and is_main_process():
            model.eval()
            moe_suffix = '_moe' if lm_config.use_moe else ''
            ckp = f'{args.save_dir}/{args.save_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
            raw_model = model.module if isinstance(model, DistributedDataParallel) else model
            raw_model = getattr(raw_model, '_orig_mod', raw_model)
            state_dict = raw_model.state_dict()
            # float32, not half: with the tiny DPO learning rate the weight changes are smaller than float16 can
            # store, so a half-precision file would be (almost) the unchanged SFT model.
            torch.save({k: v.float().cpu() for k, v in state_dict.items()}, ckp)
            lm_checkpoint(lm_config, weight=args.save_weight, model=model, optimizer=optimizer, scaler=scaler, epoch=epoch, step=step, wandb=wandb, save_dir='checkpoints/llm')
            model.train()
            del state_dict

        del x_chosen, x_rejected, y_chosen, y_rejected, mask_chosen, mask_rejected, x, y, mask
        del ref_outputs, ref_logits, ref_log_probs, outputs, logits, policy_log_probs, loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DeuModels DPO (Direct Preference Optimization)")
    parser.add_argument("--save_dir", type=str, default="out/llm", help="Model save directory")
    parser.add_argument('--save_weight', default='dpo', type=str, help="Prefix of saved weights")
    parser.add_argument("--epochs", type=int, default=1, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=4, help="batch size")
    # Tiny learning rate (4e-8): DPO only re-ranks answers the model can already write; larger rates quickly make it
    # forget what SFT taught.
    parser.add_argument("--learning_rate", type=float, default=4e-8, help="Initial learning rate (<=5e-8 recommended to avoid forgetting)")
    parser.add_argument("--warmup_ratio", type=float, default=0.0, help="Linear warmup ratio of total steps, 0 = disabled")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="Training device")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="Mixed precision type")
    parser.add_argument("--num_workers", type=int, default=0 if os.name == 'nt' else 8, help="Number of data loader workers")
    parser.add_argument("--accumulation_steps", type=int, default=1, help="Gradient accumulation steps")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="Gradient clipping threshold")
    parser.add_argument("--log_interval", type=int, default=100, help="Logging interval")
    parser.add_argument("--save_interval", type=int, default=100, help="Model save interval")
    parser.add_argument('--hidden_size', default=768, type=int, help="Hidden size")
    parser.add_argument('--num_hidden_layers', default=8, type=int, help="Number of hidden layers")
    parser.add_argument('--max_seq_len', default=1024, type=int, help="Max truncation length for training (Chinese: 1 token ≈ 1.5~1.7 chars)")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="Use MoE architecture (0=no, 1=yes)")
    parser.add_argument("--data_path", type=str, default="dataset/llm/dpo_en.jsonl", help="DPO training data path")
    parser.add_argument('--from_weight', default='full_sft', type=str, help="Weights to train from")
    parser.add_argument('--from_resume', default=0, type=int, choices=[0, 1], help="Auto-detect & resume training (0=no, 1=yes)")
    # beta = 0.15: strength of the preference push versus staying close to the reference (see dpo_loss).
    parser.add_argument('--beta', default=0.15, type=float, help="DPO beta parameter")
    parser.add_argument("--use_wandb", action="store_true", help="Use wandb")
    # ---- monitoring (trainer/train_monitor.py): TensorBoard curves, view all projects with (from llm/): tensorboard --logdir logs/tensorboard ----
    parser.add_argument("--use_tb", default=1, type=int, choices=[0, 1], help="Log to TensorBoard under --tb_dir (0=no, 1=yes)")
    parser.add_argument("--tb_dir", type=str, default="logs/tensorboard/llm", help="TensorBoard log folder, llm/logs/tensorboard/<project>/ (one sub-folder per run)")
    parser.add_argument("--eval_interval", type=int, default=500, help="Validate every N steps and at the end of each epoch; 0 = no validation")
    parser.add_argument("--eval_batches", type=int, default=50, help="Validation batches per evaluation (same rows every time); 0 = whole file")
    parser.add_argument("--val_data_path", type=str, default="", help="Validation file; '' = <data_path>_val next to the training file, 'none' = off")
    parser.add_argument("--wandb_project", type=str, default="DeuModels-DPO", help="wandb project name")
    parser.add_argument("--use_compile", default=0, type=int, choices=[0, 1], help="Use torch.compile acceleration (0=no, 1=yes)")
    args = parser.parse_args()

    # ========== 1. Init environment and random seed ==========
    local_rank = init_distributed_mode()
    if dist.is_initialized(): args.device = f"cuda:{local_rank}"
    setup_seed(42 + (dist.get_rank() if dist.is_initialized() else 0))
    
    # ========== 2. Configure dirs, model params, check ckp ==========
    os.makedirs(args.save_dir, exist_ok=True)
    lm_config = DeuConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers, use_moe=bool(args.use_moe))
    ckp_data = lm_checkpoint(lm_config, weight=args.save_weight, save_dir='checkpoints/llm') if args.from_resume==1 else None
    
    # ========== 3. Set up mixed precision ==========
    device_type = "cuda" if torch.device(args.device).type == "cuda" else "cpu"
    args.dtype = resolve_dtype(args.dtype, args.device)
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    autocast_ctx = nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast(dtype=dtype)
    
    # ========== 4. Configure wandb ==========
    wandb = None
    if args.use_wandb and is_main_process():
        import swanlab as wandb
        wandb_id = ckp_data.get('wandb_id') if ckp_data else None
        resume = 'must' if wandb_id else None
        wandb_run_name = f"DeuModels-DPO-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LR-{args.learning_rate}"
        wandb.init(project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume)
    # ========== 4b. TensorBoard: train (and val) curves in <tb_dir>/<run>_<date-time>/; also forwards to SwanLab ==========
    # From here on "wandb" is the TrainMonitor: every existing "if wandb: wandb.log(...)" now writes to TensorBoard.
    if is_main_process() and (args.use_tb or wandb is not None):
        wandb = TrainMonitor(args.save_weight, args, log_root=args.tb_dir, resume=bool(ckp_data), swanlab=wandb, tensorboard=bool(args.use_tb))
    
    # ========== 5. Define model and reference model ==========
    model, tokenizer = init_model(lm_config, args.from_weight, device=args.device)
    Logger(f'Policy model total params: {sum(p.numel() for p in model.parameters()) / 1e6:.3f} M')
    # Init reference model (ref_model frozen)
    # The reference is a second, frozen copy of the same starting weights (from_weight, by default full_sft).
    ref_model, _ = init_model(lm_config, args.from_weight, device=args.device)
    ref_model.eval()
    ref_model.requires_grad_(False)
    Logger(f'Reference model total params: {sum(p.numel() for p in ref_model.parameters()) / 1e6:.3f} M')
    
    train_ds = DPODataset(args.data_path, tokenizer, max_length=args.max_seq_len)
    # Held-out validation rows (main process only; never trained on), scored every --eval_interval steps.
    val_path = find_val_path(args.data_path, args.val_data_path) if is_main_process() and args.eval_interval > 0 else None
    val_loader = make_val_loader(DPODataset(val_path, tokenizer, max_length=args.max_seq_len), args.batch_size) if val_path else None
    Logger(f'Validation data: {val_path or "none (no validation)"}')
    train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
    scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype == 'float16'))
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)
    
    # ========== 6. Restore state from ckp ==========
    start_epoch, start_step = 0, 0
    if ckp_data:
        model.load_state_dict(ckp_data['model'])
        optimizer.load_state_dict(ckp_data['optimizer'])
        if ckp_data.get('scaler'): scaler.load_state_dict(ckp_data['scaler'])
        start_epoch = ckp_data['epoch']
        start_step = ckp_data.get('step', 0)
    
    # ========== 7. Compile and distributed wrapping ==========
    if args.use_compile == 1:
        model = torch.compile(model)
        Logger('torch.compile enabled')
    if dist.is_initialized():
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
            train_epoch(epoch, loader, len(loader) + skip, ref_model, lm_config, start_step, wandb, args.beta)
        else:
            train_epoch(epoch, loader, len(loader), ref_model, lm_config, 0, wandb, args.beta)
    
    # ========== 9. Clean up distributed processes ==========
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()