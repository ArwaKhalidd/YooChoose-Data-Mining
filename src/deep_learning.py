"""Person 4: GRU next-item recommender for YooChoose sessions.

Input contract (from Person 3): data/processed/sessions.pkl containing
{'train': list[list[item_idx]], 'val': ..., 'test': ...}; item_idx 0 is padding.
Run: python -m src.deep_learning
"""
from __future__ import annotations
import json, pickle, random
from pathlib import Path
from typing import List, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

BASE = Path(__file__).resolve().parent.parent
DATA_DIR = BASE / 'data' / 'processed'
MODEL_DIR = BASE / 'models'
RESULT_DIR = DATA_DIR
SEED = 42
MAX_SEQ_LEN = 20
EMBED_DIM = 64
HIDDEN_DIM = 128
BATCH_SIZE = 512
EPOCHS = 6
LEARNING_RATE = 1e-3
TOP_K = 10


def set_seed(seed: int = SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def load_sessions(path=DATA_DIR / 'sessions.pkl'):
    with open(path, 'rb') as f:
        sessions = pickle.load(f)
    return {k: [[int(x) for x in s if int(x) > 0] for s in v] for k, v in sessions.items()}


def infer_num_items(sessions):
    return max((max(s) for split in sessions.values() for s in split if s), default=0)


class PrefixDataset(Dataset):
    """Each prefix predicts the immediately following item."""
    def __init__(self, sessions, max_len=MAX_SEQ_LEN):
        self.samples = []
        for session in sessions:
            for end in range(1, len(session)):
                prefix = session[max(0, end - max_len):end]
                self.samples.append((prefix, session[end]))
    def __len__(self): return len(self.samples)
    def __getitem__(self, i): return self.samples[i]


def collate_batch(batch, max_len=MAX_SEQ_LEN):
    xs, ys = zip(*batch)
    x = torch.zeros((len(xs), max_len), dtype=torch.long)
    lengths = []
    for i, seq in enumerate(xs):
        seq = seq[-max_len:]
        lengths.append(len(seq))
        x[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
    return x, torch.tensor(lengths, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


class GRUNextItem(nn.Module):
    def __init__(self, num_items, embed_dim=EMBED_DIM, hidden_dim=HIDDEN_DIM, padding_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(num_items + 1, embed_dim, padding_idx=padding_idx)
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        self.dropout = nn.Dropout(0.2)
        self.output = nn.Linear(hidden_dim, num_items + 1)
    def forward(self, x, lengths=None):
        embedded = self.dropout(self.embedding(x))
        if lengths is not None:
            packed = nn.utils.rnn.pack_padded_sequence(
                embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
            _, hidden = self.gru(packed)
        else:
            _, hidden = self.gru(embedded)
        return self.output(self.dropout(hidden[-1]))


def evaluate_model(model, sessions, device, k=TOP_K, max_len=MAX_SEQ_LEN, mode="last", batch_size=512):
    if mode not in ("last", "all"):
        raise ValueError("mode must be 'last' or 'all'")
    cases = []
    for session in sessions:
        if len(session) < 2:
            continue
        if mode == "last":
            cases.append((session[:-1][-max_len:], session[-1]))
        else:
            for i in range(1, len(session)):
                cases.append((session[:i][-max_len:], session[i]))
    if not cases:
        return {f'HitRate@{k}': 0.0, f'Recall@{k}': 0.0, f'MRR@{k}': 0.0, 'n_cases': 0}

    model.eval()
    hits = 0
    rr = 0.0
    n = len(cases)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            batch = cases[start:start + batch_size]
            x, lengths, targets = collate_batch(batch, max_len=max_len)
            x, lengths = x.to(device), lengths.to(device)
            logits = model(x, lengths)
            logits[:, 0] = -1e9
            topk = torch.topk(logits, k=min(k, logits.shape[1] - 1), dim=1).indices.cpu().tolist()
            for top, target in zip(topk, targets.tolist()):
                if target in top:
                    hits += 1
                    rr += 1.0 / (top.index(target) + 1)
    return {f'HitRate@{k}': hits / n, f'Recall@{k}': hits / n, f'MRR@{k}': rr / n, 'n_cases': n}


def train_gru(sessions, epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LEARNING_RATE,
              embed_dim=EMBED_DIM, hidden_dim=HIDDEN_DIM, max_len=MAX_SEQ_LEN):
    set_seed(); device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    num_items = infer_num_items(sessions)
    ds = PrefixDataset(sessions['train'], max_len)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True,
                        collate_fn=lambda b: collate_batch(b, max_len), num_workers=0)
    model = GRUNextItem(num_items, embed_dim, hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    best_score = -1.0; history = []; best_state = None
    for epoch in range(1, epochs + 1):
        model.train(); total_loss = 0.0; total = 0
        for x, lengths, y in loader:
            x, lengths, y = x.to(device), lengths.to(device), y.to(device)
            optimizer.zero_grad(); logits = model(x, lengths)
            loss = criterion(logits, y); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); total_loss += loss.item() * len(y); total += len(y)
        val_metrics = evaluate_model(model, sessions['val'], device, max_len=max_len)
        row = {'epoch': epoch, 'train_loss': total_loss/max(total, 1), **val_metrics}
        history.append(row)
        print(f"Epoch {epoch}/{epochs} | loss={row['train_loss']:.4f} | "
              f"Recall@10={row['Recall@10']:.4f} | MRR@10={row['MRR@10']:.4f}")
        if val_metrics['MRR@10'] > best_score:
            best_score = val_metrics['MRR@10']
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None: model.load_state_dict(best_state)
    model.to(device)
    return model, device, {'num_items': num_items, 'max_seq_len': max_len,
                           'embed_dim': embed_dim, 'hidden_dim': hidden_dim,
                           'best_val_mrr10': best_score, 'history': history}


class GRURecommender:
    """Lightweight inference wrapper; recommend() returns encoded item IDs."""
    def __init__(self, model, device, max_seq_len=MAX_SEQ_LEN):
        self.model, self.device, self.max_seq_len = model, device, max_seq_len
    def recommend(self, session_items: Sequence[int], k=TOP_K):
        seq = [int(x) for x in session_items if int(x) > 0][-self.max_seq_len:]
        if not seq: return []
        x = torch.tensor([seq], dtype=torch.long, device=self.device)
        self.model.eval()
        with torch.no_grad():
            scores = self.model(x, lengths=None)[0]
            scores[0] = -1e9
            return torch.topk(scores, k=min(k, scores.numel()-1)).indices.cpu().tolist()
    def recommend_original(self, original_item_ids: Sequence[int], item2idx: dict, k=TOP_K):
        """Accept original item IDs and return original item IDs."""
        idx2item = {v: key for key, v in item2idx.items()}
        encoded = [item2idx[item] for item in original_item_ids if item in item2idx]
        recs = self.recommend(encoded, k=k)
        return [idx2item[idx] for idx in recs if idx in idx2item]


def save_model(model, metadata, folder=MODEL_DIR):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dict': model.state_dict(), 'metadata': metadata}, folder/'gru_next_item.pt')
    with open(folder/'gru_metadata.json', 'w') as f: json.dump(metadata, f, indent=2)


def load_model(folder=MODEL_DIR, device=None):
    folder = Path(folder); device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(folder/'gru_next_item.pt', map_location=device, weights_only=False)
    m = checkpoint['metadata']
    model = GRUNextItem(m['num_items'], m['embed_dim'], m['hidden_dim']).to(device)
    model.load_state_dict(checkpoint['state_dict']); model.eval()
    return GRURecommender(model, device, m['max_seq_len']), m


DEFAULT_PARAM_GRID = [
    {'embed_dim': 64, 'hidden_dim': 128, 'lr': 1e-3},
    {'embed_dim': 64, 'hidden_dim': 64, 'lr': 1e-3},
    {'embed_dim': 128, 'hidden_dim': 128, 'lr': 5e-4},
]


def tune_hyperparameters(sessions, param_grid=None, tune_epochs=2,
                         batch_size=BATCH_SIZE, max_len=MAX_SEQ_LEN):
    """Evaluate candidate GRU hyperparameters on validation and return best config + trials."""
    grid = param_grid or DEFAULT_PARAM_GRID
    trials = []
    best_cfg = None
    best_mrr = -1.0
    for cfg in grid:
        print(f"\n[Tuning GRU] {cfg} (epochs={tune_epochs})")
        _, _, meta = train_gru(
            sessions,
            epochs=tune_epochs,
            batch_size=batch_size,
            lr=cfg['lr'],
            embed_dim=cfg['embed_dim'],
            hidden_dim=cfg['hidden_dim'],
            max_len=max_len,
        )
        last_val = meta['history'][-1] if meta['history'] else {}
        trial = {
            **cfg,
            'best_val_mrr10': meta['best_val_mrr10'],
            'final_val_recall10': last_val.get('Recall@10', 0.0),
            'final_val_loss': last_val.get('train_loss', 0.0),
        }
        trials.append(trial)
        if meta['best_val_mrr10'] > best_mrr:
            best_mrr = meta['best_val_mrr10']
            best_cfg = cfg
    return best_cfg, trials


def run(tune=True, epochs=EPOCHS):
    sessions = load_sessions()
    if tune:
        best_cfg, trials = tune_hyperparameters(sessions)
        print(f"\n[Best GRU config] {best_cfg}")
    else:
        best_cfg = {'embed_dim': EMBED_DIM, 'hidden_dim': HIDDEN_DIM, 'lr': LEARNING_RATE}
        trials = []
    model, device, metadata = train_gru(
        sessions,
        epochs=epochs,
        lr=best_cfg['lr'],
        embed_dim=best_cfg['embed_dim'],
        hidden_dim=best_cfg['hidden_dim'],
    )
    metadata['best_hyperparameters'] = best_cfg
    metadata['tuning_trials'] = trials
    test_metrics = evaluate_model(model, sessions['test'], device, max_len=metadata['max_seq_len'], mode='last')
    metadata['test_metrics'] = test_metrics
    save_model(model, metadata)
    with open(RESULT_DIR/'gru_model_results.json', 'w') as f: json.dump(metadata, f, indent=2)
    print('GRU test metrics:', test_metrics)
    return model, device, metadata

if __name__ == '__main__': run()
