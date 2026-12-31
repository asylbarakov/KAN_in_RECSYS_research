import os, json, shutil, numpy as np, torch, pickle

def load_data(path):
    with open(path, 'rb') as f: return pickle.load(f)

def get_paths(work, dataset):
    # единая точка путей; для нового датасета добавьте ветку
    if dataset == 'amazon': return dict(data=f'{work}/data_r0_k5_uNone.pkl', results=f'{work}/results')
    if dataset == 'ml1m':   return dict(data=f'{work}/data_ml1m_r0_k5_uNone.pkl', results=f'{work}/results_ml1m')
    raise ValueError(f'неизвестный датасет: {dataset}')

def history(data, u, split):
    h = data['train'][u]
    return h + [int(data['val'][u])] if split == 'test' else h

@torch.no_grad()
def evaluate(score_fn, data, split='test', ks=(10, 20), batch_size=512, device=None, users=None, return_ranks=False):
    # score_fn(user_idx: np.ndarray, split: str) -> Tensor [B, n_items+1] (колонка 0 = padding)
    # просмотренные айтемы и padding исключаются; ничья по скору -> ожидаемый ранг
    # return_ranks=True: дополнительно возвращает ожидаемый 0-based ранг цели для каждого пользователя
    # (в порядке users) - нужен для бутстрепа по пользователям в 05_aggregate
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    targets = data['val'] if split == 'val' else data['test']
    users = np.arange(data['n_users']) if users is None else np.asarray(users)
    res = {f'{m}@{k}': 0.0 for k in ks for m in ('Recall', 'NDCG')}
    all_ranks = []
    for s in range(0, len(users), batch_size):
        ub = users[s:s + batch_size]
        sc = score_fn(ub, split).to(device).float().clone()
        sc[:, 0] = -float('inf')
        hs = [history(data, u, split) for u in ub]
        rows = np.concatenate([[r] * len(h) for r, h in enumerate(hs)]).astype(np.int64)
        cols = np.concatenate(hs).astype(np.int64)
        sc[torch.from_numpy(rows), torch.from_numpy(cols)] = -float('inf')
        tgt = torch.from_numpy(targets[ub]).long().to(device)
        ts = sc[torch.arange(len(ub), device=device), tgt]
        gt = (sc > ts[:, None]).sum(1).float()
        eq = (sc == ts[:, None]).sum(1).float()
        rank = gt + (eq - 1) / 2
        if return_ranks: all_ranks.append(rank.cpu().numpy())
        for k in ks:
            hit = (rank < k).float()
            res[f'Recall@{k}'] += hit.sum().item()
            res[f'NDCG@{k}'] += (hit / torch.log2(rank + 2)).sum().item()
    res = {k: v / len(users) for k, v in res.items()}
    return (res, np.concatenate(all_ranks)) if return_ranks else res

def final_eval(score_fn, data, device, batch_size=256):
    # итоговая оценка на всех пользователях: метрики и ранги для val и test
    rv, kv = evaluate(score_fn, data, 'val', batch_size=batch_size, device=device, return_ranks=True)
    rt, kt = evaluate(score_fn, data, 'test', batch_size=batch_size, device=device, return_ranks=True)
    return rv, rt, kv, kt

def user_metric(ranks, name):
    # метрика для каждого пользователя из рангов, name вида 'NDCG@10' / 'Recall@10'
    k = int(name.split('@')[1]); hit = np.asarray(ranks) < k
    return hit.astype(np.float64) if name.startswith('Recall') else hit / np.log2(np.asarray(ranks) + 2)

def save_run(results_dir, stem, out, ranks_val=None, ranks_test=None):
    os.makedirs(f'{results_dir}/ranks', exist_ok=True)
    json.dump(out, open(f'{results_dir}/{stem}.json', 'w'), indent=1)
    if ranks_val is not None: np.save(f'{results_dir}/ranks/{stem}_val.npy', np.asarray(ranks_val, np.float32))
    if ranks_test is not None: np.save(f'{results_dir}/ranks/{stem}_test.npy', np.asarray(ranks_test, np.float32))

def run_done(results_dir, stem, need_ranks=True):
    # запуск считается готовым, если есть JSON (и, при need_ranks, файл рангов для test)
    if not os.path.exists(f'{results_dir}/{stem}.json'): return False
    return (not need_ranks) or os.path.exists(f'{results_dir}/ranks/{stem}_test.npy')

def quarantine(results_dir, stem):
    # переносит файлы запуска в results/_stale (ничего не удаляется)
    os.makedirs(f'{results_dir}/_stale', exist_ok=True)
    for p in (f'{results_dir}/{stem}.json', f'{results_dir}/{stem}_log.json', f'{results_dir}/{stem}.pt',
              f'{results_dir}/ranks/{stem}_val.npy', f'{results_dir}/ranks/{stem}_test.npy'):
        if os.path.exists(p): shutil.move(p, f'{results_dir}/_stale/{os.path.basename(p)}')

def device_info():
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'
