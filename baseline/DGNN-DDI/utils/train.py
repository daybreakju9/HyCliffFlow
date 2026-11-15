"""One-fold training, evaluation and checkpoint handling."""
import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from model import build_model
from dataset import make_loader
from utils.metrics import compute_binary_metrics
from utils.seed import seed_worker, seeded_generator, set_seed

LOGGER = logging.getLogger(__name__)

def save_checkpoint(path, model, epoch, validation_loss):
    torch.save({"model_state_dict": model.state_dict(), "model_config": model.model_config,
                "epoch": int(epoch), "validation_loss": float(validation_loss),
                "label_mapping": {"negative": 0, "positive": 1}}, path)

def load_checkpoint(path, map_location="cpu"):
    payload = torch.load(path, map_location=map_location)
    config = dict(payload["model_config"]); model_type = config.pop("model_type", "mmp")
    model = build_model(model_type, **config); model.load_state_dict(payload["model_state_dict"])
    return model, payload

def _json_dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=True), encoding="utf-8")

def run_epoch(model, loader, device, criterion, optimizer=None):
    training = optimizer is not None; model.train(training); total, count = 0.0, 0
    for batch in loader:
        *graphs, labels, _ = batch
        graphs, labels = [graph.to(device) for graph in graphs], labels.to(device)
        with torch.set_grad_enabled(training):
            logits = model(*graphs); loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad(); loss.backward(); optimizer.step()
        total += loss.item() * labels.numel(); count += labels.numel()
    return total / max(count, 1)

@torch.no_grad()
def predict_loader(model, loader, device):
    model.eval(); rows, labels, probabilities = [], [], []
    for batch in loader:
        *graphs, batch_labels, batch_rows = batch
        probs = torch.sigmoid(model(*[graph.to(device) for graph in graphs])).cpu().numpy()
        rows.extend(batch_rows.numpy().tolist()); labels.extend(batch_labels.numpy().tolist()); probabilities.extend(probs.tolist())
    order = np.argsort(rows)
    return np.asarray(rows)[order], np.asarray(labels)[order], np.asarray(probabilities)[order]

def train_fold(frame, fold_indices, fold_number, config):
    set_seed(config.seed, config.deterministic); fold_dir = Path(config.run_dir) / f"fold_{fold_number}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    train_frame, val_frame, test_frame = (frame.iloc[x].copy() for x in
                                          (fold_indices.train_indices, fold_indices.validation_indices, fold_indices.test_indices))
    generator = seeded_generator(config.seed + fold_number)
    common = dict(batch_size=config.batch_size, num_workers=config.num_workers,
                  worker_init_fn=seed_worker, generator=generator)
    common["model_type"] = config.model
    train_loader = make_loader(train_frame, shuffle=True, augment_swap=True, **common)
    val_loader = make_loader(val_frame, **common); test_loader = make_loader(test_frame, **common)
    sample = train_frame.iloc[0]
    from data_preprocessing import smiles_to_graph
    sample_smiles = sample.smiles1 if config.model == "mmp" else sample.core
    node_dim = smiles_to_graph(sample_smiles).x.size(1)
    model = build_model(config.model, node_dim=node_dim, edge_dim=6, hidden_dim=config.hidden_dim,
                        message_steps=config.message_steps, num_blocks=config.num_blocks, dropout=config.dropout).to(config.device)
    positives = int(train_frame.label.sum()); negatives = len(train_frame) - positives
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(negatives / positives, device=config.device))
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: 0.96 ** epoch)
    best, stale, history = float("inf"), 0, []
    checkpoint = fold_dir / "best_model.pt"
    for epoch in range(1, config.epochs + 1):
        train_loss = run_epoch(model, train_loader, config.device, criterion, optimizer)
        val_loss = run_epoch(model, val_loader, config.device, criterion)
        history.append({"epoch": epoch, "learning_rate": optimizer.param_groups[0]["lr"],
                        "train_loss": train_loss, "validation_loss": val_loss})
        if val_loss < best - 1e-10:
            best, stale = val_loss, 0; save_checkpoint(checkpoint, model, epoch, val_loss)
        else: stale += 1
        scheduler.step()
        if stale >= config.patience: break
    pd.DataFrame(history).to_csv(fold_dir / "history.csv", index=False)
    model, _ = load_checkpoint(checkpoint, config.device); model.to(config.device)
    rows, labels, probabilities = predict_loader(model, test_loader, config.device)
    metrics = compute_binary_metrics(labels, probabilities); metrics.update({"fold": fold_number, "validation_loss": best})
    pd.DataFrame({"row_index": rows, "label": labels.astype(int), "probability": probabilities,
                  "prediction": (probabilities >= 0.5).astype(int)}).to_csv(fold_dir / "predictions.csv", index=False)
    _json_dump(fold_dir / "metrics.json", metrics)
    return metrics
