"""CPU neural classifiers with training-only scaling and validation early stopping."""

import copy
import random

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from deterioration.data import VITALS


class _Network(nn.Module):
    def __init__(self, width, hidden, dropout, sequence_indices=None):
        super().__init__()
        self.indices = sequence_indices
        if sequence_indices is not None:
            self.gru = nn.GRU(len(VITALS), hidden, batch_first=True)
            used = set(sequence_indices.ravel().tolist())
            self.other = [i for i in range(width) if i not in used]
            width = hidden + len(self.other)
        self.head = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, 1))

    def forward(self, x):
        if self.indices is not None:
            sequence = x[:, self.indices]
            _, hidden = self.gru(sequence)
            x = torch.cat((hidden[-1], x[:, self.other]), dim=1)
        return self.head(x).squeeze(1)


class NeuralClassifier:
    """MLP or GRU estimator. fit requires an independent validation set."""

    def __init__(self, sequence=False, hidden=64, dropout=0.2, lr=0.001,
                 weight_decay=0.0001, batch_size=256, epochs=50, patience=7, seed=42):
        self.sequence, self.hidden, self.dropout = sequence, hidden, dropout
        self.lr, self.weight_decay, self.batch_size = lr, weight_decay, batch_size
        self.epochs, self.patience, self.seed = epochs, patience, seed

    def fit(self, x, y, x_val, y_val):
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(1)
        self.columns_ = list(x.columns)
        indices = None
        if self.sequence:
            indices = np.array([[self.columns_.index(f"document.{v}({'t' if i == 0 else f't-{i}'})")
                                 for v in VITALS] for i in range(4, -1, -1)])
        self.scaler_ = StandardScaler().fit(x)
        train = torch.tensor(self.scaler_.transform(x), dtype=torch.float32)
        val = torch.tensor(self.scaler_.transform(x_val[self.columns_]), dtype=torch.float32)
        labels = torch.tensor(np.asarray(y), dtype=torch.float32)
        val_labels = torch.tensor(np.asarray(y_val), dtype=torch.float32)
        if labels.sum() == 0 or labels.sum() == len(labels):
            raise ValueError("Training labels must contain both classes")
        self.model_ = _Network(train.shape[1], self.hidden, self.dropout, indices)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=(len(labels) - labels.sum()) / labels.sum())
        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.lr,
                                     weight_decay=self.weight_decay)
        loader = DataLoader(TensorDataset(train, labels), batch_size=self.batch_size, shuffle=True,
                            generator=torch.Generator().manual_seed(self.seed))
        best, stale = float("inf"), 0
        for _ in range(self.epochs):
            self.model_.train()
            for batch, target in loader:
                optimizer.zero_grad()
                loss_fn(self.model_(batch), target).backward()
                optimizer.step()
            self.model_.eval()
            with torch.no_grad():
                loss = loss_fn(self.model_(val), val_labels).item()
            if loss < best - 1e-5:
                best, stale, weights = loss, 0, copy.deepcopy(self.model_.state_dict())
            else:
                stale += 1
                if stale >= self.patience:
                    break
        self.model_.load_state_dict(weights)
        return self

    def predict_proba(self, x):
        values = torch.tensor(self.scaler_.transform(x[self.columns_]), dtype=torch.float32)
        self.model_.eval()
        with torch.no_grad():
            scores = torch.sigmoid(self.model_(values)).numpy()
        return np.column_stack((1 - scores, scores))
