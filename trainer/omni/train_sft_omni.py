# Omni (speech in, speech out) training: all stages use this one script with different data and --mode; the
# recipe is in trainer/omni/train.sh. Weights go to out/omni/. Run from anywhere:   python trainer/omni/train_sft_omni.py
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
# Work from the project root whatever folder the script was started from, because every default path is relative to
# it (dataset/omni, model, out/omni, checkpoints/omni). Relative paths you pass in flags are therefore relative to the
# project root too; absolute paths work from anywhere.
os.chdir(ROOT)

import datasets
import argparse
import time
import warnings
import torch
import torch.nn as nn
import torch.distributed as dist
from contextlib import nullcontext
from torch import optim
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from model.omni import OmniConfig
from dataset.omni.omni_dataset import OmniDataset
from trainer.common.trainer_utils import get_lr, Logger, is_main_process, init_distributed_mode, setup_seed, SkipBatchSampler, resolve_dtype
from trainer.omni.omni_utils import init_omni_model, omni_checkpoint, log_model_params
from trainer.common.train_monitor import TrainMonitor, token_accuracy, find_val_path, make_val_loader, unwrap, to_device

warnings.filterwarnings('ignore')


def omni_collate_fn(batch):
    """Custom collate function handling variable-length audio_inputs and pixel_values"""
    input_ids, labels, audio_labels, audio_inputs, audio_lens, pixel_values, spk_emb = zip(*batch)
    input_ids = torch.stack(input_ids)
    labels = torch.stack(labels)
    audio_labels = torch.stack(audio_labels)
    audio_lens = torch.tensor(audio_lens, dtype=torch.long)
    valid_audios = [a for a in audio_inputs if a is not None]
    if valid_audios:
        max_t = max(a.size(1) for a in valid_audios)
        padded = [a if a.size(1) == max_t else torch.nn.functional.pad(a, (0, 0, 0, max_t - a.size(1))) for a in valid_audios]
        audio_inputs = torch.cat(padded, dim=0)
    else:
        audio_inputs = None
    valid_images = [p for p in pixel_values if p is not None]
    if valid_images:
        if hasattr(valid_images[0], 'keys'):
            keys = set.intersection(*[set(d.keys()) for d in valid_images])
            pixel_values = {k: torch.cat([d[k] for d in valid_images], dim=0) for k in keys}
        else:
            pixel_values = torch.cat(valid_images, dim=0)
    else:
        pixel_values = None
    spk_emb = torch.stack(spk_emb)
    return input_ids, labels, audio_labels, audio_inputs, audio_lens, pixel_values, spk_emb


def omni_losses(res, labels, audio_labels):
    """The two training losses of omni (moved here from train_epoch so validation computes exactly the same):
    text_loss  = cross-entropy of the text tokens (labels are already shifted by the dataset, -100 = not trained on);
    audio_loss = average over the 8 Mimi codebook layers of the audio-code cross-entropy, where the stop code 2050
                 ("speech ends here") weighs 10x so the model learns to stop talking."""
    loss_fct = nn.CrossEntropyLoss(reduction='none')
    text_loss_raw = loss_fct(res.logits.view(-1, res.logits.size(-1)), labels.view(-1))
    text_mask = (labels.view(-1) != -100).float()
    text_loss = (text_loss_raw * text_mask).sum() / (text_mask.sum() + 1e-9)
    audio_loss = res.audio_logits[0].sum() * 0
    for i, al in enumerate(res.audio_logits):
        al_flat = al.view(-1, al.size(-1))
        target_flat = audio_labels[:, i, :].reshape(-1)
        layer_loss = loss_fct(al_flat, target_flat)
        valid_mask = (target_flat != -100).float()
        stop_mask = (target_flat == 2050).float()
        weighted_loss = layer_loss * valid_mask * (1 + stop_mask * 9)
        msum = valid_mask.sum()
        if msum > 0:
            audio_loss = audio_loss + weighted_loss.sum() / (msum + 1e-9)
    return text_loss, audio_loss / 8


@torch.no_grad()
def evaluate_omni(model, loader, max_batches=0):
    """Validation text loss, audio loss and text-token accuracy (batch averages over the same batches every time)."""
    net = unwrap(model)
    net.eval()
    sums, n = {'text_loss': 0.0, 'audio_loss': 0.0, 'acc': 0.0}, 0
    for i, (input_ids, labels, audio_labels, audio_inputs, audio_lens, pixel_values, spk_emb) in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        labels, audio_labels = labels.to(args.device), audio_labels.to(args.device)
        with autocast_ctx:
            res = net(input_ids.to(args.device), audio_inputs=to_device(audio_inputs, args.device), audio_lens=audio_lens.to(args.device),
                      pixel_values=to_device(pixel_values, args.device), spk_emb=spk_emb.to(args.device))
            text_loss, audio_loss = omni_losses(res, labels, audio_labels)
        sums['text_loss'] += text_loss.item()
        sums['audio_loss'] += audio_loss.item()
        sums['acc'] += token_accuracy(res.logits, labels, shift=False)
        n += 1
    net.train()
    if not n:
        return {}
    out = {k: v / n for k, v in sums.items()}
    out['loss'] = out['text_loss'] + out['audio_loss']
    return out


def train_epoch(epoch, loader, iters, start_step=0, wandb=None):
    start_time = time.time()
    for step, (input_ids, labels, audio_labels, audio_inputs, audio_lens, pixel_values, spk_emb) in enumerate(loader, start=start_step + 1):
        input_ids = input_ids.to(args.device)
        labels = labels.to(args.device)
        audio_labels = audio_labels.to(args.device)
        audio_lens = audio_lens.to(args.device)
        if audio_inputs is not None:
            audio_inputs = audio_inputs.to(args.device)
        if pixel_values is not None:
            if hasattr(pixel_values, 'keys'):
                pixel_values = {k: v.to(args.device) for k, v in pixel_values.items()}
            else:
                pixel_values = pixel_values.to(args.device)
        spk_emb = spk_emb.to(args.device)
        lr = get_lr(epoch * iters + step, args.epochs * iters, args.learning_rate)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        with autocast_ctx:
            res = model(input_ids, audio_inputs=audio_inputs, audio_lens=audio_lens, pixel_values=pixel_values, spk_emb=spk_emb)
            text_loss, audio_loss = omni_losses(res, labels, audio_labels)
            loss = (text_loss + audio_loss + res.aux_loss) / args.accumulation_steps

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
            text_loss_val = text_loss.item() if isinstance(text_loss, torch.Tensor) else 0
            audio_loss_val = audio_loss.item() if isinstance(audio_loss, torch.Tensor) else 0
            current_lr = optimizer.param_groups[-1]['lr']
            eta_min = spend_time / max(step - start_step, 1) * (iters - step) // 60
            train_acc = token_accuracy(res.logits, labels, shift=False)  # text tokens guessed right
            Logger(f'Epoch:[{epoch+1}/{args.epochs}]({step}/{iters}), loss: {current_loss:.4f}, text: {text_loss_val:.4f}, audio: {audio_loss_val:.4f}, text acc: {train_acc:.4f}, lr: {current_lr:.8f}, epoch_time: {eta_min:.1f}min')
            if wandb: 
                wandb.log({"loss": current_loss, "text_loss": text_loss_val, 
                          "audio_loss": audio_loss_val, "acc": train_acc, "lr": current_lr, "epoch_time": eta_min}, step=epoch * iters + step)

        # Every eval_interval steps and at the end of the epoch: text/audio loss and text accuracy on held-out rows.
        if val_loader is not None and (step % args.eval_interval == 0 or step == iters):
            val = evaluate_omni(model, val_loader, args.eval_batches)
            Logger(f'  validation: loss {val["loss"]:.4f}, text {val["text_loss"]:.4f}, audio {val["audio_loss"]:.4f}, text acc {val["acc"]:.4f}')
            if wandb: wandb.log(val, step=epoch * iters + step, split='val')

        if (step % args.save_interval == 0 or step == iters) and is_main_process():
            model.eval()
            moe_suffix = '_moe' if omni_config.use_moe else ''
            ckp = f'{args.save_dir}/{args.save_weight}_{omni_config.hidden_size}{moe_suffix}.pth'
            raw_model = model.module if isinstance(model, DistributedDataParallel) else model
            raw_model = getattr(raw_model, '_orig_mod', raw_model)
            clean_state_dict = {k: v for k, v in raw_model.state_dict().items() if not k.startswith('audio_encoder.')}
            torch.save({k: v.half().cpu() for k, v in clean_state_dict.items()}, ckp)
            omni_checkpoint(omni_config, weight=args.save_weight, model=model, optimizer=optimizer, 
                          epoch=epoch, step=step, wandb=wandb, save_dir='checkpoints/omni', scaler=scaler)
            model.train()

        del input_ids, labels, audio_labels, audio_inputs, audio_lens, pixel_values, spk_emb, res, loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DeuModels-O SFT")
    parser.add_argument("--save_dir", type=str, default="out/omni", help="Model save directory")
    parser.add_argument('--save_weight', default='sft_omni', type=str, help="Prefix of saved weights")
    parser.add_argument("--epochs", type=int, default=15, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="batch size")
    parser.add_argument("--learning_rate", type=float, default=5e-4, help="Initial learning rate")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="Training device")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="Mixed precision type")
    parser.add_argument("--num_workers", type=int, default=4, help="Number of data loader workers")
    parser.add_argument("--accumulation_steps", type=int, default=1, help="Gradient accumulation steps")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="Gradient clipping threshold")
    parser.add_argument("--log_interval", type=int, default=100, help="Logging interval")
    parser.add_argument("--save_interval", type=int, default=1000, help="Model save interval")
    parser.add_argument('--hidden_size', default=768, type=int, help="Hidden size")
    parser.add_argument('--num_hidden_layers', default=8, type=int, help="Number of hidden layers")
    parser.add_argument('--max_seq_len', default=512, type=int, help="Max truncation length for training")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="Use MoE architecture")
    parser.add_argument("--data_path", type=str, default="dataset/omni/sft_t2a_mini.parquet", help="Training data path (parquet)")
    parser.add_argument("--audio_encoder_dir", type=str, default="model/pretrained/SenseVoiceSmall", help="Audio encoder path(SenseVoice)")
    parser.add_argument("--vision_dir", type=str, default="model/pretrained/siglip2-base-p32-256-ve", help="CLIP vision model path")
    parser.add_argument('--from_weight', default='full_sft', type=str, help="Weights to train from; none = no initial weights")
    parser.add_argument('--from_dir', default='out/llm', type=str, help="Folder of --from_weight: out/llm for the text model, out/omni for earlier stages")
    parser.add_argument('--from_resume', default=0, type=int, choices=[0, 1], help="Auto-detect & resume training (0=no, 1=yes)")
    parser.add_argument('--freeze_backbone', default='none', type=str, choices=['none', 'all', 'last1'], help="Freeze backbone: none = full training, all = train audio layers only, last1 = train last layer + audio layers")
    parser.add_argument('--mode', default='all', type=str, choices=['all', 'audio_proj', 'vision_proj'], help="Training mode: all = full training, audio_proj = train audio_proj only, vision_proj = train only vision_proj")
    parser.add_argument("--use_wandb", action="store_true", help="Use wandb")
    # ---- monitoring (trainer/train_monitor.py): TensorBoard curves, view all projects with (from the project root): tensorboard --logdir logs/tensorboard ----
    parser.add_argument("--use_tb", default=1, type=int, choices=[0, 1], help="Log to TensorBoard under --tb_dir (0=no, 1=yes)")
    parser.add_argument("--tb_dir", type=str, default="logs/tensorboard/omni", help="TensorBoard log folder, logs/tensorboard/<project>/ (one sub-folder per run)")
    parser.add_argument("--eval_interval", type=int, default=500, help="Validate every N steps and at the end of each epoch; 0 = no validation")
    parser.add_argument("--eval_batches", type=int, default=50, help="Validation batches per evaluation (same rows every time); 0 = whole file")
    parser.add_argument("--val_data_path", type=str, default="", help="Validation file; '' = <data_path>_val next to the training file, 'none' = off")
    parser.add_argument("--wandb_project", type=str, default="DeuModels-O-SFT", help="wandb project name")
    parser.add_argument("--use_compile", default=0, type=int, choices=[0, 1], help="Use torch.compile acceleration (0=no, 1=yes)")
    args = parser.parse_args()

    # ========== 1. Init environment and random seed ==========
    local_rank = init_distributed_mode()
    if dist.is_initialized(): 
        args.device = f"cuda:{local_rank}"
    setup_seed(42 + (dist.get_rank() if dist.is_initialized() else 0))
    
    # ========== 2. Configure dirs, model params, check ckp ==========
    os.makedirs(args.save_dir, exist_ok=True)
    omni_config = OmniConfig(
        hidden_size=args.hidden_size, 
        num_hidden_layers=args.num_hidden_layers, 
        use_moe=bool(args.use_moe)
    )
    ckp_data = omni_checkpoint(omni_config, weight=args.save_weight, save_dir='checkpoints/omni') if args.from_resume==1 else None
    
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
        wandb_run_name = f"DeuModels-O-SFT-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LR-{args.learning_rate}"
        wandb.init(project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume)
    # ========== 4b. TensorBoard: train (and val) curves in <tb_dir>/<run>_<date-time>/; also forwards to SwanLab ==========
    # From here on "wandb" is the TrainMonitor: every existing "if wandb: wandb.log(...)" now writes to TensorBoard.
    if is_main_process() and (args.use_tb or wandb is not None):
        wandb = TrainMonitor(args.save_weight, args, log_root=args.tb_dir, resume=bool(ckp_data), swanlab=wandb, tensorboard=bool(args.use_tb))
    
    # ========== 5. Define model, data, optimizer ==========
    model, tokenizer = init_omni_model(omni_config, from_weight=args.from_weight,
                                        audio_encoder_path=args.audio_encoder_dir,
                                        vision_model_path=args.vision_dir,
                                        from_dir=args.from_dir, device=args.device,
                                        freeze_backbone=args.freeze_backbone, from_resume=args.from_resume)
    
    if args.use_compile == 1:
        model = torch.compile(model)
    
    if model.audio_encoder is not None: model.audio_encoder.to(args.device)
    if model.vision_encoder is not None: model.vision_encoder.to(args.device)
    
    if args.mode == 'audio_proj':
        for p in model.parameters(): p.requires_grad = False
        for p in model.audio_proj.parameters(): p.requires_grad = True
    elif args.mode == 'vision_proj':
        for p in model.parameters(): p.requires_grad = False
        for p in model.vision_proj.parameters(): p.requires_grad = True
    log_model_params(model)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    Logger(f'Trainable: {trainable:.2f}M | Mode: {args.mode} | Freeze: {args.freeze_backbone} | Compile: {"on" if args.use_compile else "off"}')
    
    # scheduled_sampling now automatically preserves contiguity of image/audio tokens
    train_ds = OmniDataset(
        args.data_path, 
        tokenizer, 
        audio_processor=model.audio_processor,
        vision_processor=model.vision_processor,
        max_length=args.max_seq_len,
        image_token_len=model.config.image_token_len
    )
    # Held-out validation rows (main process only; never trained on), scored every --eval_interval steps.
    val_path = find_val_path(args.data_path, args.val_data_path) if is_main_process() and args.eval_interval > 0 else None
    val_loader = make_val_loader(OmniDataset(val_path, tokenizer, audio_processor=model.audio_processor, vision_processor=model.vision_processor, max_length=args.max_seq_len, image_token_len=model.config.image_token_len ), args.batch_size, collate_fn=omni_collate_fn) if val_path else None
    Logger(f'Validation data: {val_path or "none (no validation)"}')
    if val_loader is not None: val_loader.dataset.scheduled_sampling_prob = 0  # no random input noise when scoring
    
    train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
    scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype == 'float16'))
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)
    
    # ========== 6. Restore state from ckp ==========
    start_epoch, start_step = 0, 0
    if ckp_data:
        model.load_state_dict(ckp_data['model'], strict=False)
        optimizer.load_state_dict(ckp_data['optimizer'])
        scaler.load_state_dict(ckp_data['scaler'])
        start_epoch = ckp_data['epoch']
        start_step = ckp_data.get('step', 0)
    
    # ========== 7. DDP wrap model ==========
    if dist.is_initialized():
        model = DistributedDataParallel(model, device_ids=[local_rank])
    
    # ========== 8. Start training ==========
    for epoch in range(start_epoch, args.epochs):
        train_sampler and train_sampler.set_epoch(epoch)
        setup_seed(42 + epoch); indices = torch.randperm(len(train_ds)).tolist()
        skip = start_step if (epoch == start_epoch and start_step > 0) else 0
        batch_sampler = SkipBatchSampler(train_sampler or indices, args.batch_size, skip)
        loader = DataLoader(train_ds, batch_sampler=batch_sampler, collate_fn=omni_collate_fn, num_workers=args.num_workers, pin_memory=True)
        if skip > 0:
            Logger(f'Epoch [{epoch + 1}/{args.epochs}]: skipping first {start_step} steps, starting from step {start_step + 1}')
            train_epoch(epoch, loader, len(loader) + skip, start_step, wandb)
        else:
            train_epoch(epoch, loader, len(loader), 0, wandb)
    
    # ========== 9. Clean up distributed processes ==========
    if dist.is_initialized(): dist.destroy_process_group()

