"""Training monitor: TensorBoard logging, token accuracy and a validation loop, shared by every trainer.

Three things a trainer needs to see if it is learning:
  * the TRAINING loss and accuracy of the batches it trains on (noisy, but every few steps),
  * the VALIDATION loss and accuracy on held-out rows it never trains on (the honest score: if training loss keeps
    falling while validation loss rises, the model is memorising instead of learning = overfitting),
  * the learning rate, to check the schedule does what you expect.

Everything is written to TensorBoard in the log folder shared by all three modes,
    logs/tensorboard/<mode>/<run>_<date-time>/      (mode = llm, vision or omni)
one folder per run. Watch every run of every mode live with (from the project root)
    tensorboard --logdir logs/tensorboard
and open http://localhost:6006. Tags are "train/<name>" and "val/<name>"; the CUSTOM SCALARS tab draws train and val
in the same chart (loss, accuracy, perplexity). Each run folder also gets metrics.jsonl with the same numbers, one JSON
line per log call, for plotting with pandas/matplotlib yourself.

Every trainer (trainer/llm, trainer/vision, trainer/omni) imports it from trainer/common.
"""
import atexit
import datetime
import glob
import json
import math
import os

import torch
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

# How the CUSTOM SCALARS tab overlays the curves: each entry is a chart, and its tags are regular expressions, so one
# chart picks up the train and the val curve of the same metric.
LAYOUT = {
    'Train vs validation': {
        'loss': ['Multiline', [r'^(train|val)/loss$']],
        'accuracy': ['Multiline', [r'^(train|val)/(acc|reward_acc)$']],
        'perplexity': ['Multiline', [r'^(train|val)/ppl$']],
        'cross-entropy (distillation)': ['Multiline', [r'^(train|val)/ce_loss$']],
        'text loss (omni)': ['Multiline', [r'^(train|val)/text_loss$']],
        'audio loss (omni)': ['Multiline', [r'^(train|val)/audio_loss$']],
        'benchmarks (quick, during training)': ['Multiline', [r'^bench/']],
    },
}


class TrainMonitor:
    """Writes metrics to TensorBoard (and to SwanLab too when --use_wandb is on).

    It is used where the trainers used the `wandb` object, so their existing `if wandb: wandb.log({...})` calls now
    log to TensorBoard. Any other attribute (get_run, id, used to resume a SwanLab run) is passed on to SwanLab.
    Create it on the main process only (rank 0), like the original logger. Use it as "the truth" of the run's
    metrics: everything a trainer logs goes through log(), with the global step (epoch * iters + step) as x-axis.
    """

    def __init__(self, run_name, args=None, log_root='logs/tensorboard/llm', resume=False, swanlab=None, tensorboard=True):
        self.swanlab = swanlab
        self.writer = None
        if not tensorboard:  # --use_tb 0: only pass the numbers on to SwanLab (if it is on)
            self.jsonl = None
            return
        os.makedirs(log_root, exist_ok=True)
        old = sorted(glob.glob(os.path.join(log_root, f'{run_name}_2*')))
        if resume and old:
            # --from_resume 1 continues the curves of the latest run with the same name instead of starting a new one
            self.log_dir = old[-1]
        else:
            self.log_dir = os.path.join(log_root, f'{run_name}_{datetime.datetime.now():%Y%m%d-%H%M%S}')
        from torch.utils.tensorboard import SummaryWriter  # imported here so a missing tensorboard only fails if used
        self.writer = SummaryWriter(self.log_dir)
        self.writer.add_custom_scalars(LAYOUT)
        if args is not None:
            # the full command-line settings of the run, shown in the TEXT tab
            rows = '\n'.join(f'| {k} | {v} |' for k, v in sorted(vars(args).items()))
            self.writer.add_text('args', '| argument | value |\n|---|---|\n' + rows)
        self.jsonl = open(os.path.join(self.log_dir, 'metrics.jsonl'), 'a', encoding='utf-8')
        atexit.register(self.close)  # flush the last points even if the trainer never calls close()
        print(f'TensorBoard logs: {os.path.abspath(self.log_dir)}  (view: tensorboard --logdir {os.path.abspath(log_root)})')

    def log(self, metrics, step=None, split='train'):
        """Log a dict of numbers at a global step. Names without a "/" get the split as prefix: loss -> train/loss.

        If a training dict has logits_loss (cross-entropy without the MoE aux loss) but no ppl, the perplexity
        exp(logits_loss) is added: "the model is as unsure as if it picked among ppl tokens at random".
        """
        metrics = {k: float(v) for k, v in metrics.items() if v is not None}
        if split == 'train' and 'logits_loss' in metrics and 'ppl' not in metrics:
            metrics['ppl'] = math.exp(min(metrics['logits_loss'], 20.0))
        tagged = {(k if '/' in k else f'{split}/{k}'): v for k, v in metrics.items()}
        for tag, v in tagged.items():
            if self.writer is not None:
                self.writer.add_scalar(tag, v, step)
        if self.jsonl is not None:
            self.jsonl.write(json.dumps({'step': step, **tagged}) + '\n')
            self.jsonl.flush()
        if self.swanlab is not None:
            self.swanlab.log(tagged, step=step)

    def close(self):
        if self.jsonl is not None and not self.jsonl.closed:
            self.writer.close()
            self.jsonl.close()

    def __getattr__(self, name):
        # only called for attributes this class does not have: hand them to SwanLab, or say they do not exist
        swanlab = self.__dict__.get('swanlab')
        if swanlab is None:
            raise AttributeError(name)
        return getattr(swanlab, name)


def find_val_path(data_path, val_data_path=''):
    """Which validation file to use. '' = automatic: <train file>_val.<ext> next to the training file, if it exists
    (prepare_english_data.py --stages val writes those); 'none' = no validation; anything else = that file."""
    if val_data_path == 'none':
        return None
    if val_data_path:
        return val_data_path
    found = []
    for p in data_path.split(','):  # omni accepts several files joined by commas: look for each one's _val file
        base, ext = os.path.splitext(p.strip())
        if os.path.exists(f'{base}_val{ext}'):
            found.append(f'{base}_val{ext}')
    return ','.join(found) or None


def make_val_loader(dataset, batch_size, collate_fn=None, num_workers=2):
    """Validation batches in a fixed order (no shuffling), so every evaluation scores exactly the same rows and the
    points of the val curve are comparable with each other."""
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True,
                      collate_fn=collate_fn, drop_last=False)


def unwrap(model):
    """The plain model inside DDP and torch.compile wrappers (evaluating the wrappers would sync GPUs / recompile)."""
    model = model.module if isinstance(model, DistributedDataParallel) else model
    return getattr(model, '_orig_mod', model)


def to_device(x, device):
    """Move a tensor, or a dict of tensors (image processor output), to the device; leave None alone."""
    if x is None:
        return None
    if isinstance(x, dict) or hasattr(x, 'keys'):
        return {k: v.to(device) for k, v in x.items()}
    return x.to(device)


@torch.no_grad()
def token_accuracy(logits, labels, shift=True):
    """Next-token accuracy: the share of target tokens where the model's top guess (argmax) is the right token.

    Only positions with a label count (-100 = not trained on: padding, prompts in SFT). shift=True for models whose
    labels equal input_ids (logits at position t predict the token at t+1), shift=False when the labels are already
    shifted by the dataset (omni). For a 6400-token vocabulary random guessing scores ~0.02%.
    """
    if shift:
        logits, labels = logits[..., :-1, :], labels[..., 1:]
    mask = labels != -100
    n = mask.sum().item()
    if n == 0:
        return 0.0
    return ((logits.argmax(-1) == labels) & mask).sum().item() / n


@torch.no_grad()
def evaluate_lm(model, loader, device, autocast_ctx, max_batches=0, shift=True):
    """Validation loss, perplexity and token accuracy of a language model on a held-out loader.

    Batches are (input_ids, labels) or (input_ids, labels, pixel_values) for vision. The loss is averaged over
    all target tokens of all batches (not batch by batch), so long and short rows weigh by their token count. The MoE
    aux loss is left out: it is a load-balancing penalty, not a measure of the predictions. max_batches > 0 stops
    early, to keep evaluation quick on a big validation file.
    """
    net = unwrap(model)
    was_training = net.training
    net.eval()
    loss_sum, n_tok, n_correct = 0.0, 0, 0
    for i, batch in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        input_ids, labels = batch[0].to(device), batch[1].to(device)
        kwargs = {'pixel_values': to_device(batch[2], device)} if len(batch) > 2 else {}
        with autocast_ctx:
            logits = net(input_ids, **kwargs).logits
        if shift:
            logits, labels = logits[..., :-1, :], labels[..., 1:]
        mask = labels != -100
        loss_sum += torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.size(-1)), labels.reshape(-1),
                                                      ignore_index=-100, reduction='sum').item()
        n_tok += mask.sum().item()
        n_correct += ((logits.argmax(-1) == labels) & mask).sum().item()
    if was_training:
        net.train()
    if n_tok == 0:
        return {}
    loss = loss_sum / n_tok
    return {'loss': loss, 'ppl': math.exp(min(loss, 20.0)), 'acc': n_correct / n_tok, 'tokens': n_tok}
