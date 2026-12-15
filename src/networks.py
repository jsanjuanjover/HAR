"""Redes de deep learning y su entrenamiento. Funciones copiadas de 05_models_dl.ipynb."""

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn


class CNN1D(nn.Module):
    """2 bloques convolucionales, media de cada filtro en el tiempo y capa final. size = filtros del primer bloque."""
    def __init__(self, n_channels, n_classes, size, dropout):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_channels, size, kernel_size=5, padding=2), nn.BatchNorm1d(size), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(size, 2 * size, kernel_size=5, padding=2), nn.BatchNorm1d(2 * size), nn.ReLU())
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * size, n_classes))

    def forward(self, x):                       # x: (golpes, muestras, canales)
        h = self.conv(x.transpose(1, 2))        # Conv1d espera (golpes, canales, muestras)
        return self.out(h.mean(dim=2))          # media global: pocos parámetros en la capa final


class LSTMNet(nn.Module):
    """1 capa LSTM; clasifica con su último estado. size = unidades de la LSTM."""
    def __init__(self, n_channels, n_classes, size, dropout):
        super().__init__()
        self.lstm = nn.LSTM(n_channels, size, batch_first=True)
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(size, n_classes))

    def forward(self, x):
        _, (h, _) = self.lstm(x)                # h: estado tras leer la ventana entera
        return self.out(h[-1])


class CNNLSTM(nn.Module):
    """Ablación: el primer bloque de la CNN seguido de una LSTM. size = filtros y unidades de la LSTM."""
    def __init__(self, n_channels, n_classes, size, dropout):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_channels, size, kernel_size=5, padding=2), nn.BatchNorm1d(size), nn.ReLU(), nn.MaxPool1d(2))
        self.lstm = nn.LSTM(size, size, batch_first=True)
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(size, n_classes))

    def forward(self, x):
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        _, (h, _) = self.lstm(h)
        return self.out(h[-1])


def fit_predict(model_class, params, X_train, y_train, X_test, n_classes, epochs, batch_size, seed, device):
    """Normaliza con la media y la desviación de train, entrena la red y devuelve la clase predicha en X_test."""
    mean, std = X_train.mean(axis=(0, 1)), X_train.std(axis=(0, 1))     # una por canal, solo con train
    to_tensor = lambda x: torch.tensor((x - mean) / std, dtype=torch.float32, device=device)
    x_train, x_test = to_tensor(X_train), to_tensor(X_test)
    target = torch.tensor(y_train, dtype=torch.long, device=device)

    torch.manual_seed(seed)                                             # pesos iniciales, orden de los lotes y dropout
    model = model_class(X_train.shape[2], n_classes, params["size"], params["dropout"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"])
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    for _ in range(epochs):
        order = torch.randperm(len(x_train), device=device)
        for i in range(0, len(order) - batch_size + 1, batch_size):     # el último lote, incompleto, se salta
            batch = order[i:i + batch_size]
            optimizer.zero_grad()
            loss_fn(model(x_train[batch]), target[batch]).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)           # evita saltos bruscos en la LSTM
            optimizer.step()

    model.eval()
    with torch.no_grad():
        return model(x_test).argmax(dim=1).cpu().numpy()


def inner_score(model_class, params, X, y, inner_folds, n_classes, epochs, batch_size, seed, device):
    """F1 macro medio de una combinación en los folds internos. El jugador de test no interviene."""
    scores = []
    for f in inner_folds:
        y_pred = fit_predict(model_class, params, X[f["train_idx"]], y[f["train_idx"]], X[f["val_idx"]],
                             n_classes, epochs, batch_size, seed, device)
        scores.append(f1_score(y[f["val_idx"]], y_pred, average="macro"))
    return float(np.mean(scores))
