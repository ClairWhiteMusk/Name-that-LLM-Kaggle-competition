"""E025：在 RTX 4080 SUPER 上用 QLoRA 訓練 Qwen3-14B-Base 讀者 C（做法同 42，資料是 42 的 A＋B 共 72,000 篇）。
用法：python train_14b.py --model <Qwen3-14B-Base 資料夾> [--hours 6] [--smoke]
"""
import os, sys, json, time, math, random
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from transformers import AutoTokenizer, AutoModel
from peft import LoraConfig, get_peft_model
import argparse
ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True, help='Qwen3-14B-Base 的資料夾')
ap.add_argument('--hours', type=float, default=6.0, help='訓練＋預測的總時數上限')
ap.add_argument('--smoke', action='store_true', help='只跑 40 步、預測 64 篇，確認程式能跑')
args = ap.parse_args()
HERE = Path(__file__).resolve().parent
cfg = dict(model_path=args.model, work=str(HERE), smoke=not torch.cuda.is_available(),   # 沒有 GPU 時（只在雲端測試用）改用 fp32、不量化
           n_classes=18, max_len=384,
           layer_frac=[0.25, 0.40, 0.55, 0.70, 0.85, 1.0],
           lora_r=16, lora_alpha=32, lora_dropout=0.05,
           target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
           epochs=1, lr=1e-4, head_lr=1e-3, warmup_ratio=0.03, weight_decay=0.01, label_smoothing=0.05, head_dropout=0.1,
           micro_bs=2, grad_accum=8, eval_bs=8, max_grad_norm=1.0, seeds={'C': 44},
           t_start=time.time(), budget_h=args.hours, infer_reserve_h=0.4, speed_check_step=30)
R = 'C'
WORK = HERE / 'data'
OUT = HERE / ('reader_C_smoke' if args.smoke else 'reader_C')
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
FP16 = DEV == 'cuda'
seed = cfg['seeds'][R]
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
tr = pd.concat([pd.read_parquet(f) for f in sorted(WORK.glob('pool_AB_part*.parquet'))], ignore_index=True)
assert len(tr) == 72000, len(tr)
if args.smoke:
    tr = tr.sample(n=640, random_state=0).reset_index(drop=True)
off = pd.read_parquet(WORK / 'official.parquet')
if args.smoke:
    off = off.head(64)
deadline = cfg['t_start'] + cfg['budget_h'] * 3600
tok = AutoTokenizer.from_pretrained(cfg['model_path'])
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = 'right'

def log(msg):
    print(time.strftime('%H:%M:%S'), msg, flush=True)

class Reader(nn.Module):
    # 6 個深度各取平均 → LayerNorm → softmax 權重混合 → dropout → 線性層
    def __init__(self, backbone, hidden, n_layers):
        super().__init__()
        self.backbone = backbone
        self.layers = sorted(set(max(1, round(f * n_layers)) for f in cfg['layer_frac']))
        self.norm = nn.LayerNorm(hidden)
        self.mix = nn.Parameter(torch.zeros(len(self.layers)))
        self.drop = nn.Dropout(cfg['head_dropout'])
        self.head = nn.Linear(hidden, cfg['n_classes'])
    def forward(self, input_ids, attention_mask):
        hs = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True).hidden_states
        m = attention_mask.clone().float()
        m[:, 0] = 0                                   # 第一個 token 不算
        m = m.unsqueeze(-1)
        pooled = torch.stack([(hs[i].float() * m).sum(1) / m.sum(1).clamp(min=1) for i in self.layers], 1)   # (批, 層, 維)
        pooled = self.norm(pooled)
        z = (torch.softmax(self.mix, 0)[None, :, None] * pooled).sum(1)
        return self.head(self.drop(z))

def build():
    if cfg['smoke']:
        bb = AutoModel.from_pretrained(cfg['model_path'], dtype=torch.float32)
    else:
        from transformers import BitsAndBytesConfig
        from peft import prepare_model_for_kbit_training
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                                 bnb_4bit_compute_dtype=torch.float16)
        bb = AutoModel.from_pretrained(cfg['model_path'], quantization_config=bnb, dtype=torch.float16, device_map={'': 0})
        bb = prepare_model_for_kbit_training(bb, use_gradient_checkpointing=True)
    lora = LoraConfig(r=cfg['lora_r'], lora_alpha=cfg['lora_alpha'], lora_dropout=cfg['lora_dropout'],
                      target_modules=cfg['target_modules'], task_type='FEATURE_EXTRACTION')
    bb = get_peft_model(bb, lora)
    for n, p in bb.named_parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    m = Reader(bb, bb.config.hidden_size, bb.config.num_hidden_layers)
    m.norm.to(DEV); m.mix.data = m.mix.data.to(DEV); m.drop.to(DEV); m.head.to(DEV)
    if cfg['smoke']:
        m.to(DEV)
    return m

def length_batches(n_texts, lengths, bs, rng):
    # 打亂 → 每 64 批一組依長度排序 → 切成小批 → 小批順序再打亂
    idx = rng.permutation(n_texts)
    chunk = bs * 64
    batches = []
    for i in range(0, len(idx), chunk):
        c = idx[i:i + chunk]
        c = c[np.argsort(lengths[c])]
        batches += [c[j:j + bs] for j in range(0, len(c), bs)]
    return [batches[i] for i in rng.permutation(len(batches))]

def encode(texts):
    f = tok(texts, truncation=True, max_length=cfg['max_len'], padding=True, return_tensors='pt')
    return f['input_ids'].to(DEV), f['attention_mask'].to(DEV)

@torch.no_grad()
def predict(m, texts):
    m.eval()
    order = np.argsort([len(t) for t in texts])
    out = np.zeros((len(texts), cfg['n_classes']), dtype=np.float32)
    for i in range(0, len(texts), cfg['eval_bs']):
        b = order[i:i + cfg['eval_bs']]
        ids, am = encode([texts[j] for j in b])
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=FP16):
            out[b] = m(ids, am).float().cpu().numpy()
    return out

if (OUT / 'done.json').exists():
    log(f'讀者 {R} 已完成（{OUT / "done.json"}），跳過'); sys.exit(0)
OUT.mkdir(exist_ok=True)
t0 = time.time()
m = build()
lora_p = [p for n, p in m.backbone.named_parameters() if p.requires_grad]
head_p = list(m.norm.parameters()) + [m.mix] + list(m.head.parameters())
log(f'讀者 {R}：訓練 {len(tr):,} 篇；可訓練參數 {sum(p.numel() for p in lora_p + head_p) / 1e6:.1f} M；讀第 {m.layers} 層')
opt = torch.optim.AdamW([{'params': lora_p, 'lr': cfg['lr']}, {'params': head_p, 'lr': cfg['head_lr']}], weight_decay=cfg['weight_decay'])
base_lr = [cfg['lr'], cfg['head_lr']]
rng = np.random.default_rng(seed)
texts, labels = tr['text'].tolist(), torch.tensor(tr['label'].to_numpy(), device=DEV)
lengths = np.array([len(t) for t in texts])
micro = [b for ep in range(cfg['epochs']) for b in length_batches(len(texts), lengths, cfg['micro_bs'], rng)]
total = math.ceil(len(micro) / cfg['grad_accum'])
planned = total
warm = max(1, int(cfg['warmup_ratio'] * total))
def lr_scale(step):
    if step < warm:
        return (step + 1) / warm
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total - warm))))
scaler = torch.amp.GradScaler('cuda', enabled=FP16)
lossf = nn.CrossEntropyLoss(label_smoothing=cfg['label_smoothing'])
step, losses, rows = 0, [], []
m.train()
for i, b in enumerate(micro):
    ids, am = encode([texts[j] for j in b])
    with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=FP16):
        logits = m(ids, am)
    loss = lossf(logits.float(), labels[b]) / cfg['grad_accum']
    scaler.scale(loss).backward()
    losses.append(loss.item() * cfg['grad_accum'])
    if (i + 1) % cfg['grad_accum'] == 0 or i + 1 == len(micro):
        for g, lr0 in zip(opt.param_groups, base_lr):
            g['lr'] = lr0 * lr_scale(step)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(lora_p + head_p, cfg['max_grad_norm'])
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        step += 1
        sp = (time.time() - t0) / step
        if step == cfg['speed_check_step']:
            left = deadline - cfg['infer_reserve_h'] * 3600 - time.time()
            can = step + int(left / sp)
            if can < total:
                log(f'⚠️ 速度 {sp:.1f} s/step，原本 {total} 步做不完，縮短成 {can} 步（只讀前 {can / total:.0%} 的文章）')
                total = can
        if step % 20 == 0 or step == total:
            rows.append({'step': step, 'loss': float(np.mean(losses[-80:])), 'sec_per_step': sp})
            log(f'讀者 {R} step {step}/{total} loss {rows[-1]["loss"]:.4f} {sp:.1f} s/step，還要約 {(total - step) * sp / 60:.0f} 分鐘'
                + (f'，GPU 記憶體峰值 {torch.cuda.max_memory_allocated() / 1e9:.1f} GB' if FP16 else ''))
        if step >= total or time.time() > deadline - cfg['infer_reserve_h'] * 3600:
            break
train_h = (time.time() - t0) / 3600
t1 = time.time()
z = predict(m, off['text'].tolist())
np.save(OUT / 'official_logits.npy', z)
m.backbone.save_pretrained(OUT / 'adapter')
torch.save({'norm': m.norm.state_dict(), 'mix': m.mix.detach().cpu(), 'head': m.head.state_dict(), 'layers': m.layers}, OUT / 'head.pt')
pd.DataFrame(rows).to_csv(OUT / 'train_log.csv', index=False)
yy = off['label'].to_numpy()
ba = float(np.mean([np.mean(z[yy == c].argmax(1) == c) for c in np.unique(yy)]))
json.dump({'reader': R, 'model_path': cfg['model_path'], 'cfg': {k: v for k, v in cfg.items() if k != 't_start'}, 'smoke': args.smoke, 'n_train': len(texts), 'steps_done': step, 'steps_planned': planned, 'train_hours': round(train_h, 3),
           'predict_min': round((time.time() - t1) / 60, 1), 'official_ba_all_2699': round(ba, 4),
           'mix_weights': [round(float(w), 3) for w in torch.softmax(m.mix.detach().float(), 0).cpu()],
           'gpu': torch.cuda.get_device_name(0) if FP16 else 'cpu', 'peak_gb': round(torch.cuda.max_memory_allocated() / 1e9, 1) if FP16 else 0,
           'versions': {'torch': torch.__version__, 'transformers': __import__('transformers').__version__, 'peft': __import__('peft').__version__}},
          open(OUT / 'done.json', 'w'), indent=1)
log(f'讀者 {R} 完成：{step}/{planned} 步，訓練 {train_h:.2f} 小時；官方 2,699 篇 BA（只看）{ba:.4f}')
