"""Ejecutar desde la raíz: python -m src.train"""
import argparse
import csv
import json
from pathlib import Path
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.optim import Adam
from .data import load_ag_news, synthetic_news, prepare_data, CLASSES, SHA256
from .engine import select_device, seed_everything, train_epoch, evaluate
from .model import NewsClassifier

ROOT = Path(__file__).resolve().parents[1]


def update_readme(report, metadata):
    path = ROOT / "README.md"
    start, end = "<!-- RESULTS_START -->", "<!-- RESULTS_END -->"
    body = path.read_text(encoding="utf-8")
    a, b = body.index(start) + len(start), body.index(end)
    lines = [f"PyTorch: `{metadata['torch']}` · Dispositivo: `{metadata['device']}` · Learning rate: `{metadata['learning_rate']}`.",
             "", "| Época | Train loss | Train accuracy | Val loss | Val accuracy |",
             "|---:|---:|---:|---:|---:|"]
    for row in report:
        lines.append(f"| {row['epoch']} | {row['train_loss']:.4f} | {row['train_accuracy']:.2%} | {row['val_loss']:.4f} | {row['val_accuracy']:.2%} |")
    first, last = report[0], report[-1]
    best = min(report, key=lambda row: row['val_loss'])
    trend = 'disminuyó' if last['train_loss'] < first['train_loss'] else 'no disminuyó'
    val_trend = 'disminuyó' if last['val_loss'] < first['val_loss'] else 'no disminuyó'
    lines += ["", f"La pérdida de entrenamiento {trend} entre la primera y la última época ({first['train_loss']:.4f} → {last['train_loss']:.4f}). La pérdida de validación {val_trend} ({first['val_loss']:.4f} → {last['val_loss']:.4f}). La menor pérdida de validación se registró en la época {best['epoch']}.",
              "", "La comparación de ambas curvas permite identificar señales de sobreajuste, sin concluir generalización sobre el test reservado. Los resultados corresponden a AG News y no a la prueba sintética.",
              "", "![Curvas de entrenamiento y validación](reports/ag_news/learning_curves.png)", "", "Evidencia: [métricas CSV](reports/ag_news/metrics.csv) · [configuración JSON](reports/ag_news/run.json)."]
    path.write_text(body[:a] + "\n\n" + "\n".join(lines) + "\n\n" + body[b:], encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Prueba sintética offline, no evidencia de AG News")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-features", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--update-readme", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.max_features, args.threads) <= 0 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Los hiperparámetros deben ser positivos")
    if args.smoke and args.update_readme:
        parser.error("Los resultados sintéticos no pueden actualizar el README de la entrega")
    torch.set_num_threads(args.threads)
    seed_everything(args.seed)
    device = select_device()
    print(f"PyTorch {torch.__version__} | dispositivo {device}", flush=True)
    texts, labels = synthetic_news() if args.smoke else load_ag_news(ROOT / "data" / "train.csv")
    train, val, vectorizer, train_ids, val_ids = prepare_data(texts, labels, args.seed, args.max_features, args.batch_size)
    model = NewsClassifier(len(vectorizer.vocabulary_)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=args.learning_rate)
    print(f"Train={len(train_ids)} | Val={len(val_ids)} | Features={len(vectorizer.vocabulary_)}", flush=True)
    rows = []
    for epoch in range(1, args.epochs + 1):
        tl, ta = train_epoch(model, train, criterion, optimizer, device)
        vl, va = evaluate(model, val, criterion, device)
        row = dict(epoch=epoch, train_loss=tl, train_accuracy=ta, val_loss=vl, val_accuracy=va)
        rows.append(row)
        print(f"Epoch {epoch:02d}/{args.epochs:02d} | train loss={tl:.4f} acc={ta:.2%} | val loss={vl:.4f} acc={va:.2%}", flush=True)
    name = "smoke" if args.smoke else "ag_news"
    out = ROOT / "reports" / name
    out.mkdir(parents=True, exist_ok=True)
    metadata = dict(dataset="SYNTHETIC QA ONLY" if args.smoke else "AG News", torch=str(torch.__version__),
                    device=str(device), seed=args.seed, learning_rate=args.learning_rate, epochs=args.epochs,
                    batch_size=args.batch_size, features=len(vectorizer.vocabulary_), max_features=args.max_features,
                    hidden_dim=64, optimizer="Adam", loss="CrossEntropyLoss", test_used=False,
                    train_size=len(train_ids), val_size=len(val_ids), classes=list(CLASSES),
                    train_counts=np.bincount(labels[train_ids], minlength=4).tolist(),
                    val_counts=np.bincount(labels[val_ids], minlength=4).tolist(),
                    dataset_sha256=None if args.smoke else SHA256)
    with (out / "metrics.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    (out / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric, title in zip(axes, ("loss", "accuracy"), ("Pérdida", "Accuracy")):
        for split, label in (("train", "Entrenamiento"), ("val", "Validación")):
            ax.plot([r['epoch'] for r in rows], [r[f'{split}_{metric}'] for r in rows], marker="o", label=label)
        ax.set(title=title, xlabel="Época"); ax.legend(); ax.grid(alpha=.25)
    fig.suptitle("QA SINTÉTICO — no AG News" if args.smoke else "AG News — Checkpoint 1")
    fig.tight_layout(); fig.savefig(out / "learning_curves.png", dpi=160); plt.close(fig)
    if args.update_readme:
        update_readme(rows, metadata)
    print(f"PASS: {name} | {out}", flush=True)


if __name__ == "__main__":
    main()
