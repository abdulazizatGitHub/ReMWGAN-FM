"""
PyTorch (GPU) port of classification/classifier.py and classification/classifier_binary.py.

Mirrors the Keras setup as closely as possible:
  * Dense(256, relu) -> Dense(128, relu) -> Dropout(0.2) -> Dense(64, relu) -> output
  * Keras default init: Glorot-uniform weights, zero biases
  * Adam(lr=0.001, betas=(0.9, 0.999), eps=1e-7)  (Keras defaults)
  * multi-class: softmax + categorical cross-entropy, batch 128, 50 epochs
  * binary     : sigmoid + binary cross-entropy, batch 64, 50 epochs, threshold 0.5,
                 label 1 = Normal (class 0), label 0 = Attack (classes 1..4)
  * 10 seeds (0..9), shuffle every epoch

Usage:
  python classification/classifier_torch.py <balanced.pkl> <output_dir> --mode multi|binary [--class-names A,B,...]
"""
import argparse
import csv
import os
import pickle
import random
import time

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (classification_report, roc_auc_score, f1_score, recall_score, accuracy_score,
                             confusion_matrix, precision_score, precision_recall_fscore_support, roc_curve, auc)

parser = argparse.ArgumentParser()
parser.add_argument('data_path')
parser.add_argument('output_dir')
parser.add_argument('--mode', choices=['multi', 'binary'], default='multi')
parser.add_argument('--epochs', type=int, default=50)
parser.add_argument('--seeds', type=int, default=10)
parser.add_argument('--class-names', default='')
args = parser.parse_args()

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == 'cuda' else ''))

with open(args.data_path, 'rb') as f:
    tr_samples, tr_labels, te_samples, te_labels = pickle.load(f)
tr_labels = np.asarray(tr_labels).astype(int)
te_labels = np.asarray(te_labels).astype(int)
print(f"Training samples: {tr_samples.shape}, label counts: {np.bincount(tr_labels)}")
print(f"Test samples:     {te_samples.shape}, label counts: {np.bincount(te_labels)}")

binary = args.mode == 'binary'
if binary:
    # 1 for normal (class 0), 0 for all attacks (classes 1..4) -- same as classifier_binary.py
    y_tr = (tr_labels == 0).astype(int)
    y_te = (te_labels == 0).astype(int)
    n_out, batch_size = 1, 64
    target_names = ['0', '1']
else:
    y_tr, y_te = tr_labels, te_labels
    n_out, batch_size = int(max(tr_labels.max(), te_labels.max()) + 1), 128
    target_names = [str(i) for i in range(n_out)]
class_names = args.class_names.split(',') if args.class_names else None

input_dim = tr_samples.shape[1]
X_tr = torch.tensor(np.asarray(tr_samples), dtype=torch.float32, device=device)
Y_tr = torch.tensor(y_tr, dtype=torch.float32 if binary else torch.long, device=device)
X_te = torch.tensor(np.asarray(te_samples), dtype=torch.float32, device=device)

output_dir = args.output_dir
os.makedirs(output_dir, exist_ok=True)


def build_model():
    model = nn.Sequential(
        nn.Linear(input_dim, 256), nn.ReLU(),
        nn.Linear(256, 128), nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(128, 64), nn.ReLU(),
        nn.Linear(64, n_out),
    )
    for m in model.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)  # Keras glorot_uniform
            nn.init.zeros_(m.bias)
    return model.to(device)


def train_and_evaluate(seed):
    print(f"\n===== Seed {seed} =====")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model = build_model()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-7)
    loss_fn = nn.BCEWithLogitsLoss() if binary else nn.CrossEntropyLoss()
    n = len(X_tr)
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        # Accumulate on the GPU; read back once per epoch (avoids a GPU sync every batch).
        total = torch.zeros((), device=device)
        correct = torch.zeros((), device=device)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = X_tr[idx], Y_tr[idx]
            out = model(xb)
            if binary:
                out = out.squeeze(1)
            loss = loss_fn(out, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            with torch.no_grad():
                total += loss.detach() * len(idx)
                pred = (out > 0).float() if binary else out.argmax(1)
                correct += (pred == yb).sum()
        print(f"  Seed {seed} | Epoch {epoch + 1:2d}/{args.epochs} | loss {total.item() / n:.4f} | "
              f"train acc {correct.item() / n:.4f} | {time.time() - t0:5.1f}s", flush=True)

    model.eval()
    with torch.no_grad():
        logits = torch.cat([model(X_te[i:i + 8192]) for i in range(0, len(X_te), 8192)])
        if binary:
            pre = torch.sigmoid(logits.squeeze(1)).cpu().numpy()
        else:
            pre = torch.softmax(logits, dim=1).cpu().numpy()

    y_true = y_te
    if binary:
        y_pred = (pre > 0.5).astype(int)
        recall = recall_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred)
        auc_score = roc_auc_score(y_true, pre)
    else:
        y_pred = pre.argmax(1)
        recall = recall_score(y_true, y_pred, average='macro')
        f1 = f1_score(y_true, y_pred, average='macro')
        precision = precision_score(y_true, y_pred, average='macro')
        onehot = np.eye(n_out)[y_true]
        auc_score = roc_auc_score(onehot, pre, multi_class='ovo')
    acc = accuracy_score(y_true, y_pred)

    # Confusion matrix (row-normalised, like the Keras scripts)
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype('float') / cm.sum(axis=1, keepdims=True)
    plt.figure(figsize=(8, 6) if not binary else (6, 5))
    sns.heatmap(cm_normalized, annot=True, cmap='Blues', fmt='.2f',
                xticklabels=class_names if (class_names and not binary) else 'auto',
                yticklabels=class_names if (class_names and not binary) else 'auto')
    plt.xlabel('Predicted labels')
    plt.ylabel('True labels')
    plt.title(f'Confusion Matrix (Seed: {seed})')
    plt.savefig(os.path.join(output_dir, f'confusion_matrix_seed_{seed}.png'))
    plt.close()

    # ROC curves
    plt.figure(figsize=(10, 8) if not binary else (7, 6))
    if binary:
        fpr, tpr, _ = roc_curve(y_true, pre)
        plt.plot(fpr, tpr, lw=2, label=f'ROC curve (area = {auc(fpr, tpr):.2f})')
    else:
        for i in range(n_out):
            fpr, tpr, _ = roc_curve(onehot[:, i], pre[:, i])
            name = class_names[i] if class_names else str(i)
            plt.plot(fpr, tpr, lw=2, label=f'ROC curve of class {name} (area = {auc(fpr, tpr):.2f})')
    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'Receiver Operating Characteristic (ROC) Curves (Seed: {seed})')
    plt.legend(loc='lower right')
    plt.savefig(os.path.join(output_dir, f'roc_curves_seed_{seed}.png'))
    plt.close()

    # Per-seed metric bar plot
    metrics = [acc, recall, f1, precision]
    plt.figure(figsize=(6, 4))
    plt.bar(['Accuracy', 'Recall', 'F1 Score', 'Precision'], metrics, color=['blue', 'orange', 'green', 'red'])
    plt.ylim(0, 1)
    plt.title(f'Metrics for Seed {seed}')
    for i, v in enumerate(metrics):
        plt.text(i, v + 0.01, f'{v:.2f}', ha='center')
    plt.ylabel('Score')
    os.makedirs(os.path.join(output_dir, 'matrices_bar_plots'), exist_ok=True)
    plt.savefig(os.path.join(output_dir, 'matrices_bar_plots', f'metrics_bar_seed_{seed}.png'))
    plt.close()

    # Text report (overwrite, never append)
    report = classification_report(y_true, y_pred, target_names=target_names, digits=4)
    with open(os.path.join(output_dir, f'results_{seed}.txt'), 'w') as f:
        f.write(f"Seed: {seed}\n")
        f.write(f"Accuracy: {acc:.4f}, F1: {f1:.4f}, Recall: {recall:.4f}, Precision: {precision:.4f}, AUC: {auc_score:.4f}\n")
        f.write(f"Classification Report:\n{report}\n")
        f.write(f"Confusion matrix (counts):\n{cm}\n")

    print(f"  -> Accuracy: {acc:.4f}, F1: {f1:.4f}, Recall: {recall:.4f}, Precision: {precision:.4f}, AUC: {auc_score:.4f}")
    p_c, r_c, f_c, _ = precision_recall_fscore_support(y_true, y_pred, zero_division=0)
    return {'seed': seed, 'accuracy': acc, 'recall': recall, 'f1': f1, 'precision': precision, 'auc': auc_score,
            'per_class': (p_c, r_c, f_c)}


results = [train_and_evaluate(seed) for seed in range(args.seeds)]

# Per-seed curves (same as the Keras scripts)
seeds = [r['seed'] for r in results]
for key, color, folder, fname in [('accuracy', 'blue', 'accuracy_plots', 'accuracy_per_seed.png'),
                                  ('recall', 'orange', 'recall_plots', 'recall_per_seed.png'),
                                  ('f1', 'green', 'f1_score_plots', 'f1_per_seed.png'),
                                  ('precision', 'red', 'precision_plots', 'precision_per_seed.png')]:
    plt.figure(figsize=(8, 5))
    plt.plot(seeds, [r[key] for r in results], marker='o', color=color, label=key.capitalize())
    plt.title(f'{key.capitalize()} per Seed')
    plt.xlabel('Seed')
    plt.ylabel(key.capitalize())
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(True)
    os.makedirs(os.path.join(output_dir, folder), exist_ok=True)
    plt.savefig(os.path.join(output_dir, folder, fname))
    plt.close()

# Per-seed CSV
with open(os.path.join(output_dir, 'summary_per_seed.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['seed', 'accuracy', 'recall', 'f1', 'precision', 'auc'])
    for r in results:
        w.writerow([r['seed']] + [f"{r[k]:.4f}" for k in ['accuracy', 'recall', 'f1', 'precision', 'auc']])

# Mean +- std summary (use these numbers in the paper)
P = np.array([r['per_class'][0] for r in results])
R = np.array([r['per_class'][1] for r in results])
F = np.array([r['per_class'][2] for r in results])
names = (class_names if (class_names and not binary) else
         (['Attack (0)', 'Normal (1)'] if binary else target_names))
lines = [f"Mode: {args.mode} | data: {args.data_path} | seeds: {args.seeds} | epochs: {args.epochs} | device: {device}",
         "", "Overall (mean +- std over seeds):"]
for k in ['accuracy', 'precision', 'recall', 'f1', 'auc']:
    v = np.array([r[k] for r in results])
    lines.append(f"  {k:9s}: {v.mean():.4f} +- {v.std(ddof=1):.4f}   (min {v.min():.4f}, max {v.max():.4f})")
lines += ["", "Per class (mean +- std over seeds):",
          f"  {'class':12s} {'precision':>17s} {'recall':>17s} {'f1':>17s}"]
for i, name in enumerate(names):
    lines.append(f"  {name:12s} {P[:, i].mean():.4f} +- {P[:, i].std(ddof=1):.4f} "
                 f"{R[:, i].mean():.4f} +- {R[:, i].std(ddof=1):.4f} {F[:, i].mean():.4f} +- {F[:, i].std(ddof=1):.4f}")
lines.append(f"  {'macro avg':12s} {P.mean(1).mean():.4f} +- {P.mean(1).std(ddof=1):.4f} "
             f"{R.mean(1).mean():.4f} +- {R.mean(1).std(ddof=1):.4f} {F.mean(1).mean():.4f} +- {F.mean(1).std(ddof=1):.4f}")
summary = '\n'.join(lines)
with open(os.path.join(output_dir, 'summary_mean_std.txt'), 'w') as f:
    f.write(summary + '\n')
print('\n' + summary)
print(f"\nAll results saved to {output_dir}")
