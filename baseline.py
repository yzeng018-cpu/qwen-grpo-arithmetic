"""Single-GPU LoRA + GRPO training, deterministic inference, sampling and an SFT warm start.

Extended from the course starter baseline.py. With default arguments `train` reproduces the
starter run exactly (prompt p0, q/v rank 8, G=4, 64 completion tokens, beta=0.02, lr 2e-5).

Modes
  train    GRPO on train.csv (optionally filtered by difficulty / pass rate, optionally
           starting from an existing adapter: SFT warm start or curriculum stage 2)
  predict  single greedy completion per question; this is the leaderboard path
  sample   K sampled completions per TRAINING question -> per-question pass rates (for data
           filtering) and the model's own correct traces (for the SFT warm start)
  sft      supervised warm start on the model's own correct traces from `sample`

Every output directory gets run_config.json. `predict` reads the prompt from the adapter's
run_config.json, so a trained adapter is always evaluated with the prompt it was trained on.
"""
import argparse, csv, json, time, random
from collections import Counter, defaultdict
from pathlib import Path
from reward import messages, parse_answer, REWARDS, PROMPTS, INVALID

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
CAP = 1_000_000
MAX_NEW_TOKENS_RULE = 128          # competition limit for inference
LEVELS = ('easy', 'medium', 'hard')

# ---------------------------------------------------------------- helpers
def load_base():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available(): raise RuntimeError('Select a GPU runtime.')
    # V100/T4 do not support native BF16. No FlashAttention or vLLM required.
    bf16 = torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if bf16 else torch.float16
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side='left')
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype, attn_implementation='sdpa').to('cuda')
    return model, tok, bf16

def add_lora(model, a):
    """New LoRA adapter, or continue training an existing one (--init-adapter)."""
    from peft import LoraConfig, get_peft_model, PeftModel
    if a.init_adapter:
        model = PeftModel.from_pretrained(model, str(a.init_adapter), is_trainable=True)
        print(f'Continuing from adapter {a.init_adapter} (its rank/targets are kept)')
    else:
        targets = [t.strip() for t in a.targets.split(',') if t.strip()]
        model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=a.rank, lora_alpha=a.alpha or 2*a.rank,
                                                 target_modules=targets, lora_dropout=0.0, bias='none'))
    # FP32 trainable adapters are important for FP16 gradient scaling.
    for p in model.parameters():
        if p.requires_grad: p.data = p.data.float()
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Trainable parameters: {n:,}'); assert 0 < n <= CAP, f'{n:,} exceeds the {CAP:,} cap'
    return model, n

def read_csv(path):
    with open(path, newline='') as f: return list(csv.DictReader(f))

def train_rows(a):
    """Training rows, with optional difficulty and pass-rate filters. Refuses non-training data."""
    rows = read_csv(a.data)
    bad = [r['id'] for r in rows if not r['id'].startswith('train')]
    if bad: raise ValueError(f'{a.data} contains non-training ids (e.g. {bad[0]}); only train.csv may be used for training')
    if a.difficulties:
        keep = set(a.difficulties.split(','))
        rows = [r for r in rows if r['difficulty'] in keep]
    if a.pass_file:
        rate = {r['id']: float(r['pass_rate']) for r in read_csv(a.pass_file)}
        rows = [r for r in rows if r['id'] in rate and a.min_pass <= rate[r['id']] <= a.max_pass]
    counts = Counter(r['difficulty'] for r in rows)
    print(f'Training rows: {len(rows)} ' + str({k: counts.get(k, 0) for k in LEVELS}))
    if not rows: raise ValueError('no training rows left after filtering')
    return rows

def adapter_prompt(adapter):
    cfg = Path(adapter) / 'run_config.json'
    return json.loads(cfg.read_text()).get('prompt', 'p0') if cfg.exists() else 'p0'

def resolve_prompt(a):
    if a.prompt: return a.prompt
    return adapter_prompt(a.adapter) if getattr(a, 'adapter', None) else 'p0'

def save_config(a, *dirs):
    cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
        (Path(d) / 'run_config.json').write_text(json.dumps(cfg, indent=2))

def chat_text(tok, expression, prompt):
    return tok.apply_chat_template(messages(expression, prompt), tokenize=False, add_generation_prompt=True)

# ---------------------------------------------------------------- GRPO
def train(a):
    import torch
    from datasets import Dataset
    from transformers import set_seed
    from trl import GRPOConfig, GRPOTrainer
    set_seed(a.seed)
    if a.init_adapter and adapter_prompt(a.init_adapter) != a.prompt:
        print(f'WARNING: {a.init_adapter} was trained with prompt {adapter_prompt(a.init_adapter)}, this run uses {a.prompt}')
    completions_per_step = a.batch * a.grad_accum
    if completions_per_step % a.num_generations:
        raise ValueError(f'batch*grad_accum ({completions_per_step}) must be divisible by num_generations ({a.num_generations})')
    model, tok, bf16 = load_base()
    model, n = add_lora(model, a)
    rows = train_rows(a)
    ds = Dataset.from_list([{'prompt': messages(r['expression'], a.prompt), 'answer': int(r['answer'])} for r in rows])
    prompts_per_step = completions_per_step // a.num_generations
    print(f'{prompts_per_step} prompt group(s) x {a.num_generations} completions per optimizer step; '
          f'{prompts_per_step * a.steps} prompts over {a.steps} steps (~{prompts_per_step * a.steps / len(rows):.2f} epochs)')
    cfg = GRPOConfig(output_dir=str(a.output), max_steps=a.steps, per_device_train_batch_size=a.batch,
                     gradient_accumulation_steps=a.grad_accum, num_generations=a.num_generations,
                     max_prompt_length=a.max_prompt_length, max_completion_length=a.max_completion_length,
                     learning_rate=a.lr, lr_scheduler_type=a.scheduler, warmup_ratio=a.warmup_ratio,
                     temperature=a.temperature, top_p=1.0, top_k=None, beta=a.beta, loss_type=a.loss_type,
                     scale_rewards=not a.no_scale_rewards, mask_truncated_completions=a.mask_truncated,
                     num_iterations=1, fp16=not bf16, bf16=bf16, gradient_checkpointing=True,
                     gradient_checkpointing_kwargs={'use_reentrant': False}, use_vllm=False,
                     logging_steps=a.logging_steps, save_strategy='no', report_to='none',
                     remove_unused_columns=False, seed=a.seed)
    trainer = GRPOTrainer(model=model, args=cfg, processing_class=tok, reward_funcs=REWARDS[a.reward], train_dataset=ds)
    start = time.monotonic(); torch.cuda.reset_peak_memory_stats()
    trainer.train()
    trainer.save_model(str(a.output/'adapter')); tok.save_pretrained(str(a.output/'adapter'))
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output/'history.json').write_text(json.dumps(trainer.state.log_history, indent=2))
    stats = {'trainable_parameters': n, 'seconds': time.monotonic()-start,
             'peak_allocated_gib': torch.cuda.max_memory_allocated()/2**30, 'gpu': torch.cuda.get_device_name(),
             'steps': a.steps, 'seed': a.seed, 'train_rows': len(rows)}
    (a.output/'stats.json').write_text(json.dumps(stats, indent=2)); print(stats)
    save_config(a, a.output, a.output/'adapter')

# ---------------------------------------------------------------- inference (leaderboard path)
def predict(a):
    import torch
    from peft import PeftModel
    assert a.max_new_tokens <= MAX_NEW_TOKENS_RULE, f'competition allows at most {MAX_NEW_TOKENS_RULE} new tokens'
    prompt = resolve_prompt(a)
    model, tok, _ = load_base()
    if a.adapter: model = PeftModel.from_pretrained(model, str(a.adapter))
    model.eval(); model.config.use_cache = True
    rows = read_csv(a.data)
    if a.limit: rows = rows[:a.limit]
    # Qwen's generation_config sets repetition_penalty=1.1 (the starter inherits it); TRL samples with 1.0.
    gen_kw = {} if a.repetition_penalty is None else {'repetition_penalty': a.repetition_penalty}
    print(f'Prompt {prompt}, adapter {a.adapter}, greedy, max_new_tokens={a.max_new_tokens}, '
          f'repetition_penalty={a.repetition_penalty or model.generation_config.repetition_penalty}')
    preds = []; traces = []
    for i in range(0, len(rows), a.batch):
        batch = rows[i:i+a.batch]
        prompts = [chat_text(tok, r['expression'], prompt) for r in batch]
        inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors='pt').to('cuda')
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=a.max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id, use_cache=True, **gen_kw)
        texts = tok.batch_decode(ids[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        for r, t in zip(batch, texts):
            pred = parse_answer(t); preds.append({'id': r['id'], 'answer': pred})
            traces.append({'id': r['id'], 'completion': t, 'prediction': pred})
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['id', 'answer']); w.writeheader(); w.writerows(preds)
    a.output.with_suffix('.jsonl').write_text(''.join(json.dumps(t)+'\n' for t in traces))
    a.output.with_suffix('.meta.json').write_text(json.dumps(
        {'prompt': prompt, 'adapter': str(a.adapter) if a.adapter else None, 'max_new_tokens': a.max_new_tokens,
         'repetition_penalty': a.repetition_penalty, 'data': str(a.data), 'n': len(rows)}, indent=2))
    if rows and 'answer' in rows[0]:
        for level in ('all',) + LEVELS:
            pairs = [(r, p) for r, p in zip(rows, preds) if level == 'all' or r['difficulty'] == level]
            if pairs: print(f'{level}: {sum(int(r["answer"])==p["answer"] for r,p in pairs)/len(pairs):.2%} (n={len(pairs)})')
    print(f'Invalid answers: {sum(p["answer"] == INVALID for p in preds)}')
    print(f'Saved {len(preds)} predictions to {a.output}')

# ---------------------------------------------------------------- sampling: pass rates + traces
def sample(a):
    import torch
    from peft import PeftModel
    from transformers import set_seed
    set_seed(a.seed)
    prompt = resolve_prompt(a)
    model, tok, _ = load_base()
    if a.adapter: model = PeftModel.from_pretrained(model, str(a.adapter))
    model.eval(); model.config.use_cache = True
    rows = read_csv(a.data)
    if any(not r['id'].startswith('train') for r in rows):
        raise ValueError('sample is only for training questions (its outputs feed training)')
    if a.limit: rows = rows[:a.limit]
    print(f'Sampling {a.k} completions per question for {len(rows)} questions, prompt {prompt}, T={a.temperature}')
    out_rows = []; traces = []; start = time.monotonic()
    for i in range(0, len(rows), a.batch):
        batch = rows[i:i+a.batch]
        inputs = tok([chat_text(tok, r['expression'], prompt) for r in batch], padding=True,
                     add_special_tokens=False, return_tensors='pt').to('cuda')
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=a.max_new_tokens, do_sample=True, temperature=a.temperature,
                                 top_p=1.0, top_k=0, repetition_penalty=1.0, num_return_sequences=a.k, pad_token_id=tok.pad_token_id, use_cache=True)
        texts = tok.batch_decode(ids[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        for j, r in enumerate(batch):
            comps = texts[j*a.k:(j+1)*a.k]
            preds = [parse_answer(t) for t in comps]
            correct = [p == int(r['answer']) for p in preds]
            out_rows.append({**r, 'pass_rate': sum(correct)/a.k, 'n_valid': sum(p != INVALID for p in preds)})
            traces.append({'id': r['id'], 'expression': r['expression'], 'answer': int(r['answer']),
                           'prompt': prompt, 'completions': comps, 'correct': correct})
        if (i // a.batch) % 10 == 0: print(f'  {i+len(batch)}/{len(rows)}  {time.monotonic()-start:.0f}s', flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0])); w.writeheader(); w.writerows(out_rows)
    a.output.with_suffix('.jsonl').write_text(''.join(json.dumps(t)+'\n' for t in traces))
    print(f'Saved pass rates to {a.output} and traces to {a.output.with_suffix(".jsonl")}')
    print('level   mean_pass  all_wrong  mixed(useful for GRPO)  all_right')
    for level in ('all',) + LEVELS:
        s = [r['pass_rate'] for r in out_rows if level == 'all' or r['difficulty'] == level]
        if s: print(f'{level:7} {sum(s)/len(s):9.2%} {sum(x==0 for x in s)/len(s):10.2%} '
                    f'{sum(0<x<1 for x in s)/len(s):23.2%} {sum(x==1 for x in s)/len(s):10.2%}')

# ---------------------------------------------------------------- SFT warm start on self-generated traces
def sft(a):
    import torch
    from transformers import set_seed, get_linear_schedule_with_warmup
    set_seed(a.seed); random.seed(a.seed)
    model, tok, bf16 = load_base()
    model, n = add_lora(model, a)
    examples = []
    for line in Path(a.samples).read_text().splitlines():
        t = json.loads(line)
        if not t['id'].startswith('train'): raise ValueError('SFT traces must come from training questions')
        if t['prompt'] != a.prompt:
            raise ValueError(f'traces were sampled with prompt {t["prompt"]} but --prompt is {a.prompt}')
        good = list(dict.fromkeys(c.strip() for c, ok in zip(t['completions'], t['correct']) if ok))
        random.shuffle(good)
        examples += [(t['expression'], c) for c in good[:a.per_question]]
    print(f'SFT examples: {len(examples)} correct self-generated completions')
    tok.padding_side = 'right'
    end = tok.convert_tokens_to_ids('<|im_end|>')
    data = []
    for expr, comp in examples:
        p = tok(chat_text(tok, expr, a.prompt), add_special_tokens=False)['input_ids']
        c = tok(comp, add_special_tokens=False)['input_ids'] + [end]
        data.append((p + c, [-100]*len(p) + c))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    total = a.epochs * ((len(data) + a.batch - 1) // a.batch)
    sched = get_linear_schedule_with_warmup(opt, int(0.05*total), total)
    dtype = torch.bfloat16 if bf16 else torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=not bf16)
    model.train(); model.config.use_cache = False
    history = []; step = 0; start = time.monotonic(); torch.cuda.reset_peak_memory_stats()
    for epoch in range(a.epochs):
        random.shuffle(data)
        for i in range(0, len(data), a.batch):
            chunk = data[i:i+a.batch]; L = max(len(x) for x, _ in chunk)
            ids = torch.tensor([x + [tok.pad_token_id]*(L-len(x)) for x, _ in chunk], device='cuda')
            lab = torch.tensor([y + [-100]*(L-len(y)) for _, y in chunk], device='cuda')
            att = torch.tensor([[1]*len(x) + [0]*(L-len(x)) for x, _ in chunk], device='cuda')
            with torch.autocast('cuda', dtype=dtype):
                loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step(); step += 1
            history.append({'step': step, 'epoch': epoch, 'loss': loss.item()})
            if step % 20 == 0: print(f'step {step}/{total} epoch {epoch} loss {loss.item():.4f}', flush=True)
    model.save_pretrained(str(a.output/'adapter')); tok.padding_side = 'left'; tok.save_pretrained(str(a.output/'adapter'))
    (a.output/'history.json').write_text(json.dumps(history, indent=2))
    stats = {'trainable_parameters': n, 'seconds': time.monotonic()-start, 'examples': len(examples),
             'peak_allocated_gib': torch.cuda.max_memory_allocated()/2**30, 'gpu': torch.cuda.get_device_name(),
             'steps': step, 'seed': a.seed}
    (a.output/'stats.json').write_text(json.dumps(stats, indent=2)); print(stats)
    save_config(a, a.output, a.output/'adapter')

# ---------------------------------------------------------------- CLI
def lora_args(p):
    p.add_argument('--targets', default='q_proj,v_proj', help='comma-separated LoRA target modules')
    p.add_argument('--rank', type=int, default=8)
    p.add_argument('--alpha', type=float, default=None, help='LoRA alpha (default 2*rank)')
    p.add_argument('--init-adapter', type=Path, default=None, help='continue from this adapter (SFT warm start / curriculum)')
    p.add_argument('--prompt', choices=PROMPTS, default='p0')
    p.add_argument('--seed', type=int, default=42)

if __name__ == '__main__':
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest='mode', required=True)
    t = sub.add_parser('train'); lora_args(t)
    t.add_argument('--data', type=Path, default=Path('train.csv')); t.add_argument('--output', type=Path, default=Path('run'))
    t.add_argument('--steps', type=int, default=150); t.add_argument('--lr', type=float, default=2e-5)
    t.add_argument('--scheduler', default='linear'); t.add_argument('--warmup-ratio', type=float, default=0.0)
    t.add_argument('--num-generations', type=int, default=4, help='group size G')
    t.add_argument('--batch', type=int, default=2, help='completions per micro-batch')
    t.add_argument('--grad-accum', type=int, default=4, help='batch*grad_accum completions per optimizer step')
    t.add_argument('--max-completion-length', type=int, default=64); t.add_argument('--max-prompt-length', type=int, default=512)
    t.add_argument('--temperature', type=float, default=0.9); t.add_argument('--beta', type=float, default=0.02)
    t.add_argument('--loss-type', choices=['grpo', 'bnpo', 'dr_grpo'], default='grpo')
    t.add_argument('--no-scale-rewards', action='store_true', help='do not divide advantages by the group std')
    t.add_argument('--mask-truncated', action='store_true', help='exclude truncated completions from the loss')
    t.add_argument('--reward', choices=sorted(REWARDS), default='r0')
    t.add_argument('--difficulties', default='', help='e.g. easy,medium (curriculum stage)')
    t.add_argument('--pass-file', type=Path, default=None, help='pass-rate CSV from `sample`')
    t.add_argument('--min-pass', type=float, default=0.0); t.add_argument('--max-pass', type=float, default=1.0)
    t.add_argument('--logging-steps', type=int, default=5)
    e = sub.add_parser('predict')
    e.add_argument('--data', type=Path, default=Path('validation.csv')); e.add_argument('--adapter', type=Path)
    e.add_argument('--output', type=Path, default=Path('predictions.csv')); e.add_argument('--batch', type=int, default=16)
    e.add_argument('--limit', type=int, default=0); e.add_argument('--prompt', choices=PROMPTS, default=None,
                   help="default: the adapter's training prompt, or p0 without an adapter")
    e.add_argument('--max-new-tokens', type=int, default=128)
    e.add_argument('--repetition-penalty', type=float, default=None,
                   help="default: the model's generation_config value (1.1, as in the starter); 1.0 matches GRPO sampling")
    s = sub.add_parser('sample')
    s.add_argument('--data', type=Path, default=Path('train.csv')); s.add_argument('--adapter', type=Path)
    s.add_argument('--output', type=Path, default=Path('samples/train_samples.csv'))
    s.add_argument('--prompt', choices=PROMPTS, default=None); s.add_argument('--k', type=int, default=8)
    s.add_argument('--temperature', type=float, default=0.9); s.add_argument('--max-new-tokens', type=int, default=128)
    s.add_argument('--batch', type=int, default=16, help='questions per generate call (x k sequences)')
    s.add_argument('--limit', type=int, default=0); s.add_argument('--seed', type=int, default=42)
    f = sub.add_parser('sft'); lora_args(f)
    f.add_argument('--samples', type=Path, required=True, help='traces .jsonl written by `sample`')
    f.add_argument('--output', type=Path, default=Path('sft_run'))
    f.add_argument('--per-question', type=int, default=2, help='max distinct correct traces per question')
    f.add_argument('--epochs', type=int, default=2)
    f.add_argument('--batch', type=int, default=4, help='16 runs out of memory on a T4 with the few-shot prompts (~450 tokens)')
    f.add_argument('--lr', type=float, default=1e-4)
    a = p.parse_args()
    {'train': train, 'predict': predict, 'sample': sample, 'sft': sft}[a.mode](a)
