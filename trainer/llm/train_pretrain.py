# Step 3 of the pipeline: pretraining. Teaches a randomly initialised DeuModels English by next-token prediction on
# dataset/pretrain_en.jsonl, and writes out/pretrain_768.pth.
# Run from trainer/llm:   python train_pretrain.py   (multi-GPU: torchrun --nproc_per_node 2
# train_pretrain.py)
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
import torch.distributed as dist
from contextlib import nullcontext
from torch import optim, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from model.llm import DeuConfig
from dataset.llm.lm_dataset import PretrainDataset
from trainer.common.trainer_utils import get_lr, Logger, is_main_process, lm_checkpoint, init_distributed_mode, setup_seed, init_model, SkipBatchSampler, resolve_dtype
from trainer.common.train_monitor import TrainMonitor, token_accuracy, evaluate_lm, find_val_path, make_val_loader
from trainer.common.train_bench import quick_bench, format_scores, TASKS as BENCH_TASKS

warnings.filterwarnings('ignore')


# One pass over the data. 'step' counts batches (micro-steps); the weights are only updated every
# accumulation_steps batches. iters = number of batches in this epoch.
def train_epoch(epoch, loader, iters, start_step=0, wandb=None):
    start_time = time.time()
    for step, (input_ids, labels) in enumerate(loader, start=start_step + 1):
        input_ids = input_ids.to(args.device)
        labels = labels.to(args.device)
        # Global position in training (epoch * iters + step) decides the learning rate (see get_lr in trainer_utils).
        lr = get_lr(epoch * iters + step, args.epochs * iters, args.learning_rate, args.warmup_ratio)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        # Mixed precision: the forward pass runs in bfloat16 (half the memory, faster on tensor cores) while the
        # weights
        # stay in float32.
        with autocast_ctx:
            # Passing labels makes the model compute the next-token cross-entropy loss itself (see
            # DeuForCausalLM.forward).
            res = model(input_ids, labels=labels)
            # aux_loss is the MoE load-balancing loss (0 for the dense model).
            loss = res.loss + res.aux_loss
            # Gradient accumulation: divide by accumulation_steps so that adding up the gradients of N small batches
            # equals
            # the gradient of one batch N times larger (32 x 8 = 256 samples per update by default).
            loss = loss / args.accumulation_steps

        # Backpropagation: compute d(loss)/d(weight) for every weight and ADD it to .grad (it accumulates until
        # zeroed).
        scaler.scale(loss).backward()

        # Every accumulation_steps batches (and at the end of the epoch): apply the summed gradient.
        if step % args.accumulation_steps == 0 or step == iters:
            # Gradient clipping: if the gradient vector is longer than grad_clip (1.0), shrink it. Protects against a
            # single
            # bad batch blowing up the weights. unscale_ first undoes the float16 loss scaling so the norm is measured
            # correctly.
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

            # AdamW update of every weight, then clear the gradients for the next accumulation round.
            scaler.step(optimizer)
            scaler.update()

            optimizer.zero_grad(set_to_none=True)

        if step % args.log_interval == 0 or step == iters:
            spend_time = time.time() - start_time
            # Undo the division above so the printed loss is the real per-token loss.
            current_loss = loss.item() * args.accumulation_steps
            current_aux_loss = res.aux_loss.item() if res.aux_loss is not None else 0.0
            current_logits_loss = current_loss - current_aux_loss
            current_lr = optimizer.param_groups[-1]['lr']
            # Rough minutes left in this epoch, from the average time per step so far.
            eta_min = spend_time / max(step - start_step, 1) * (iters - step) // 60
            train_acc = token_accuracy(res.logits, labels)  # share of next tokens guessed right in this batch
            Logger(f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}), loss: {current_loss:.4f}, logits_loss: {current_logits_loss:.4f}, aux_loss: {current_aux_loss:.4f}, acc: {train_acc:.4f}, lr: {current_lr:.8f}, epoch_time: {eta_min:.1f}min')
            if wandb: wandb.log({"loss": current_loss, "logits_loss": current_logits_loss, "aux_loss": current_aux_loss, "acc": train_acc, "learning_rate": current_lr, "epoch_time": eta_min}, step=epoch * iters + step)

        # Every save_interval steps: write the light fp16 weights to out/ (what eval scripts and the next stage load)
        # and
        # the full resume state to checkpoints/llm/.
        # Every eval_interval steps and at the end of the epoch: loss / perplexity / accuracy on the validation rows.
        if val_loader is not None and (step % args.eval_interval == 0 or step == iters):
            val = evaluate_lm(model, val_loader, args.device, autocast_ctx, args.eval_batches)
            Logger(f'  validation: loss {val["loss"]:.4f}, ppl {val["ppl"]:.2f}, acc {val["acc"]:.4f} ({val["tokens"]:,} tokens)')
            if wandb: wandb.log(val, step=epoch * iters + step, split='val')

        # Every bench_interval steps and at the end of the epoch: quick benchmark scores (trainer/train_bench.py) on
        # the same first bench_limit questions of each task, so you see the model get better at real questions over
        # training (TensorBoard: bench/<task>, bench/avg). Main process only, like validation; ~30 s each time.
        if args.bench_interval > 0 and is_main_process() and (step % args.bench_interval == 0 or step == iters):
            bench = quick_bench(model, tokenizer, args.bench_tasks, args.bench_limit)
            Logger(f'  benchmarks ({args.bench_limit}/task): {format_scores(bench)}')
            if wandb: wandb.log({f'bench/{k}': v for k, v in bench.items() if k != 'seconds'}, step=epoch * iters + step)

        if (step % args.save_interval == 0 or step == iters) and is_main_process():
            model.eval()
            moe_suffix = '_moe' if lm_config.use_moe else ''
            ckp = f'{args.save_dir}/{args.save_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
            raw_model = model.module if isinstance(model, DistributedDataParallel) else model
            raw_model = getattr(raw_model, '_orig_mod', raw_model)
            state_dict = raw_model.state_dict()
            torch.save({k: v.half().cpu() for k, v in state_dict.items()}, ckp)
            lm_checkpoint(lm_config, weight=args.save_weight, model=model, optimizer=optimizer, scaler=scaler, epoch=epoch, step=step, wandb=wandb, save_dir='checkpoints/llm')
            model.train()
            del state_dict

        # Free GPU memory of this batch before the next one.
        del input_ids, labels, res, loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DeuModels Pretraining")
    parser.add_argument("--save_dir", type=str, default="out/llm", help="Model save directory")
    parser.add_argument('--save_weight', default='pretrain', type=str, help="Prefix of saved weights")
    parser.add_argument("--epochs", type=int, default=2, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="batch size")
    parser.add_argument("--learning_rate", type=float, default=5e-4, help="Initial learning rate")
    parser.add_argument("--warmup_ratio", type=float, default=0.0, help="Linear warmup ratio of total steps, 0 = disabled")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="Training device")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="Mixed precision type")
    parser.add_argument("--num_workers", type=int, default=0 if os.name == 'nt' else 8, help="Number of data loader workers")
    parser.add_argument("--accumulation_steps", type=int, default=8, help="Gradient accumulation steps")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="Gradient clipping threshold")
    parser.add_argument("--log_interval", type=int, default=100, help="Logging interval")
    parser.add_argument("--save_interval", type=int, default=1000, help="Model save interval")
    parser.add_argument('--hidden_size', default=768, type=int, help="Hidden size")
    parser.add_argument('--num_hidden_layers', default=8, type=int, help="Number of hidden layers")
    # 340 tokens is about 1,240 characters with the English tokenizer (3.64 chars/token), so the 200-1,200 character
    # chunks in pretrain_en.jsonl almost always fit (the help text's 1.5-1.7 chars/token was for Chinese).
    parser.add_argument('--max_seq_len', default=340, type=int, help="Max truncation length for training (Chinese: 1 token ≈ 1.5~1.7 chars)")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="Use MoE architecture (0=no, 1=yes)")
    parser.add_argument('--seed', default=42, type=int, help="Random seed (under DDP each rank uses seed+rank, each epoch seed+epoch)")
    parser.add_argument("--data_path", type=str, default="dataset/llm/pretrain_en.jsonl", help="Pretraining data path")
    parser.add_argument('--from_weight', default='none', type=str, help="Weights to train from; none = from scratch")
    parser.add_argument('--from_resume', default=0, type=int, choices=[0, 1], help="Auto-detect & resume training (0=no, 1=yes)")
    parser.add_argument("--use_wandb", action="store_true", help="Use wandb")
    # ---- monitoring (trainer/train_monitor.py): TensorBoard curves, view all projects with (from llm/): tensorboard --logdir logs/tensorboard ----
    parser.add_argument("--use_tb", default=1, type=int, choices=[0, 1], help="Log to TensorBoard under --tb_dir (0=no, 1=yes)")
    parser.add_argument("--tb_dir", type=str, default="logs/tensorboard/llm", help="TensorBoard log folder, llm/logs/tensorboard/<project>/ (one sub-folder per run)")
    parser.add_argument("--eval_interval", type=int, default=500, help="Validate every N steps and at the end of each epoch; 0 = no validation")
    parser.add_argument("--eval_batches", type=int, default=50, help="Validation batches per evaluation (same rows every time); 0 = whole file")
    parser.add_argument("--val_data_path", type=str, default="", help="Validation file; '' = <data_path>_val next to the training file, 'none' = off")
    # ---- quick benchmarks during training (trainer/train_bench.py); final numbers: eval_bench.py on the saved weights ----
    parser.add_argument("--bench_interval", type=int, default=0, help="Run quick lm-eval benchmarks every N steps and at the end of each epoch; 0 = off (e.g. 2000)")
    parser.add_argument("--bench_limit", type=int, default=200, help="Questions per task for the quick benchmarks (same first N every time; 200 = ~30 s, stderr ~3 points)")
    parser.add_argument("--bench_tasks", type=str, default=BENCH_TASKS, help="Comma list of lm-eval tasks for the quick benchmarks")
    parser.add_argument("--wandb_project", type=str, default="DeuModels-Pretrain", help="wandb project name")
    parser.add_argument("--use_compile", default=0, type=int, choices=[0, 1], help="Use torch.compile acceleration (0=no, 1=yes)")
    args = parser.parse_args()

    # ========== 1. Init environment and random seed ==========
    local_rank = init_distributed_mode()
    if dist.is_initialized(): args.device = f"cuda:{local_rank}"
    setup_seed(args.seed + (dist.get_rank() if dist.is_initialized() else 0))
    
    # ========== 2. Configure dirs, model params, check ckp ==========
    os.makedirs(args.save_dir, exist_ok=True)
    # Model shape: 768 hidden, 8 layers, dense or MoE. Must match every later stage that loads this checkpoint.
    lm_config = DeuConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers, use_moe=bool(args.use_moe))
    # With --from_resume 1, load checkpoints/llm/pretrain_768_resume.pth if it exists.
    ckp_data = lm_checkpoint(lm_config, weight=args.save_weight, save_dir='checkpoints/llm') if args.from_resume==1 else None
    
    # ========== 3. Set up mixed precision ==========
    device_type = "cuda" if torch.device(args.device).type == "cuda" else "cpu"
    args.dtype = resolve_dtype(args.dtype, args.device)
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    # autocast = run matmuls in bf16/fp16 automatically; on CPU there is nothing to do.
    autocast_ctx = nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast(dtype=dtype)
    
    # ========== 4. Configure wandb ==========
    wandb = None
    if args.use_wandb and is_main_process():
        # SwanLab is a wandb-compatible logger; it is imported under the name wandb so the rest of the code stays the
        # same.
        import swanlab as wandb
        wandb_id = ckp_data.get('wandb_id') if ckp_data else None
        resume = 'must' if wandb_id else None
        wandb_run_name = f"DeuModels-Pretrain-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LearningRate-{args.learning_rate}"
        wandb.init(project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume)
    # ========== 4b. TensorBoard: train (and val) curves in <tb_dir>/<run>_<date-time>/; also forwards to SwanLab ==========
    # From here on "wandb" is the TrainMonitor: every existing "if wandb: wandb.log(...)" now writes to TensorBoard.
    if is_main_process() and (args.use_tb or wandb is not None):
        wandb = TrainMonitor(args.save_weight, args, log_root=args.tb_dir, resume=bool(ckp_data), swanlab=wandb, tensorboard=bool(args.use_tb))
    
    # ========== 5. Define model, data, optimizer ==========
    # from_weight='none' -> random initial weights (pretraining starts from scratch).
    model, tokenizer = init_model(lm_config, args.from_weight, device=args.device)
    train_ds = PretrainDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
    # Held-out validation rows (main process only; never trained on), scored every --eval_interval steps.
    val_path = find_val_path(args.data_path, args.val_data_path) if is_main_process() and args.eval_interval > 0 else None
    val_loader = make_val_loader(PretrainDataset(val_path, tokenizer, max_length=args.max_seq_len), args.batch_size) if val_path else None
    Logger(f'Validation data: {val_path or "none (no validation)"}')
    # Multi-GPU: each process gets a different slice of the data.
    train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
    # GradScaler only does something for float16; with bfloat16 it is a no-op.
    scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype == 'float16'))
    # AdamW: Adam (per-weight adaptive step sizes from running averages of the gradient and its square) with weight
    # decay applied separately.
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
    # torch.compile fuses operations into faster GPU kernels (first steps are slow while it compiles).
    if args.use_compile == 1:
        model = torch.compile(model)
        Logger('torch.compile enabled')
    if dist.is_initialized():
        model = DistributedDataParallel(model, device_ids=[local_rank])
    
    # ========== 8. Start training ==========
    for epoch in range(start_epoch, args.epochs):
        train_sampler and train_sampler.set_epoch(epoch)
        # A new random order of all samples each epoch, reproducible from the seed.
        setup_seed(args.seed + epoch); indices = torch.randperm(len(train_ds)).tolist()
        # When resuming mid-epoch, skip the batches that were already trained on.
        skip = start_step if (epoch == start_epoch and start_step > 0) else 0
        batch_sampler = SkipBatchSampler(train_sampler or indices, args.batch_size, skip)
        loader = DataLoader(train_ds, batch_sampler=batch_sampler, num_workers=args.num_workers, pin_memory=True)
        if skip > 0: 
            Logger(f'Epoch [{epoch + 1}/{args.epochs}]: skipping first {start_step} steps, starting from step {start_step + 1}')
            train_epoch(epoch, loader, len(loader) + skip, start_step, wandb)
        else:
            train_epoch(epoch, loader, len(loader), 0, wandb)
    
    # ========== 9. Clean up distributed processes ==========
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()