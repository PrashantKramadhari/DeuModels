"""Quick benchmarks DURING training: watch the model get better at real questions, not only at predicting the next token.

Validation loss (train_monitor.evaluate_lm) says how well the model predicts held-out text. That is the best signal
that training works, but it is not what we finally care about: can the model pick the sensible answer to a question?
This module answers that every --bench_interval steps, with the same EleutherAI lm-evaluation-harness tasks that
eval_bench.py runs on finished models (arc_easy, piqa, openbookqa, hellaswag, social_iqa), and logs the scores to
TensorBoard as bench/<task> and bench/avg, next to the val curves (CUSTOM SCALARS tab, chart "Benchmarks").

How one question is scored (no text is generated):
    question  "Which is a mammal?"   options  "a shark" | "a dolphin" | "a trout" | "a frog"
    For each option the model computes log P(option | question), the sum of the log-probabilities of the option's
    tokens. The option with the highest value is the model's answer. acc = share of questions answered right;
    acc_norm divides each option's log-probability by its length in bytes first, so long options are not punished
    just for having more tokens (each extra token can only lower the sum).

Why a SUBSET (--bench_limit, default 200 questions per task): the full test sets have ~16,600 questions and take
minutes; 200 per task take ~20-40 s on an RTX 3080 for this 64M model. The subset is always the same first N
questions, so the points of the curve are comparable with each other. The price is noise: with 200 questions the
standard error is about 3 points (more for piqa), so read the TREND over many points, not one step-to-step change.
For the final, precise numbers run eval_bench.py on the saved weights (all questions).

The model is scored as it is in memory (no conversion, no file written): lm-eval accepts any Hugging Face
PreTrainedModel, and DeuForCausalLM is one.
"""
import time

import torch

from trainer.common.train_monitor import unwrap

TASKS = 'arc_easy,piqa,openbookqa,hellaswag,social_iqa'
CHANCE = {'arc_easy': .25, 'piqa': .5, 'openbookqa': .25, 'hellaswag': .25, 'social_iqa': 1 / 3}


@torch.no_grad()
def quick_bench(model, tokenizer, tasks=TASKS, limit=200, batch_size=32, chat_template=False):
    """Score the live model on the first `limit` questions of each task. Returns {task: score, 'avg': mean, ...}.

    The score per task is acc_norm when the task has it (arc_easy, piqa, openbookqa, hellaswag), else acc
    (social_iqa): the length-corrected number is the fairer one for multiple-choice options of different length.
    'avg_over_chance' = how many points the average is above random guessing (0 = the model knows nothing yet).
    chat_template=False for pretraining (the model has never seen the chat format), True for SFT and later stages.
    """
    import lm_eval
    from lm_eval.models.huggingface import HFLM

    net = unwrap(model)                       # the plain model inside DDP / torch.compile wrappers
    was_training = net.training
    net.eval()                                # dropout off, so every score is deterministic
    t0 = time.time()
    # HFLM wraps the in-memory model; lm-eval then builds the (context, option) pairs, batches them and reads the
    # log-probabilities from model(...).logits. It runs in the model's own dtype (float32 here) on its device.
    lm = HFLM(pretrained=net, tokenizer=tokenizer, batch_size=batch_size, backend='causal')
    out = lm_eval.simple_evaluate(model=lm, tasks=tasks.split(','), limit=limit, apply_chat_template=chat_template,
                                  log_samples=False, verbosity='ERROR')
    if was_training:
        net.train()

    scores, over_chance = {}, []
    for task, r in out['results'].items():
        s = r.get('acc_norm,none', r.get('acc,none'))
        if s is None:
            continue
        scores[task] = s
        over_chance.append(s - CHANCE.get(task, 0))
    if scores:
        scores['avg'] = sum(v for k, v in scores.items()) / len(scores)
        scores['avg_over_chance'] = sum(over_chance) / len(over_chance)
    scores['seconds'] = time.time() - t0
    return scores


def format_scores(scores):
    """One log line: 'arc_easy 31.5 | piqa 58.0 | ... | avg 36.2 (+4.1 over chance) [27s]'."""
    parts = [f'{k} {100 * v:.1f}' for k, v in scores.items() if k not in ('avg', 'avg_over_chance', 'seconds')]
    if 'avg' in scores:
        parts.append(f'avg {100 * scores["avg"]:.1f} ({100 * scores["avg_over_chance"]:+.1f} over chance)')
    return ' | '.join(parts) + f' [{scores.get("seconds", 0):.0f}s]'
