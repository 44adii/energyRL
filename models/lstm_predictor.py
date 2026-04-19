"""
LSTM Peak Load Predictor
=========================
Recurrent neural network for 24-hour ahead peak load forecasting.

Uses a stacked LSTM to capture temporal dependencies in electricity
demand patterns, enabling proactive grid management.

Architecture:
    Input: Sequence of past 24-hour features (demand, solar, wind, hour, price)
    LSTM layers: 2-layer stacked LSTM with dropout
    Output: 24-hour demand forecast (kWh)

This enables the grid operator to:
  - Anticipate peak demand periods
  - Pre-charge batteries before peaks
  - Arrange renewable energy dispatch proactively
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Optional
import os


class LSTMPredictor(nn.Module):
    """
    Stacked LSTM for electricity demand forecasting.

    Args:
        input_dim: Number of input features per timestep (5: demand, solar, wind, hour, price)
        hidden_dim: LSTM hidden state dimension
        n_layers: Number of stacked LSTM layers
        output_dim: Forecast horizon (24 hours)
        dropout: Dropout probability between LSTM layers
    """

    def __init__(self,
                 input_dim: int = 5,
                 hidden_dim: int = 64,
                 n_layers: int = 2,
                 output_dim: int = 24,
                 dropout: float = 0.2):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.n_layers = n_layers

        # ── LSTM Encoder ──────────────────────────────────────────
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,         # Input shape: (batch, seq_len, features)
            dropout=dropout if n_layers > 1 else 0.0,
            bidirectional=False,
        )

        # ── Attention mechanism ───────────────────────────────────
        # Learns to focus on most relevant timesteps
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        )

        # ── Output Head ───────────────────────────────────────────
        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

        # Layer norm for stability
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch_size, seq_len, input_dim)

        Returns:
            forecast: Shape (batch_size, output_dim) — demand forecast per hour
        """
        # LSTM: all hidden states for all timesteps
        lstm_out, (h_n, c_n) = self.lstm(x)  # lstm_out: (batch, seq_len, hidden)

        # ── Temporal attention ────────────────────────────────────
        # Score each timestep's importance
        attn_scores = self.attention(lstm_out)           # (batch, seq_len, 1)
        attn_weights = torch.softmax(attn_scores, dim=1) # Normalize over time
        # Weighted sum: context vector
        context = (attn_weights * lstm_out).sum(dim=1)  # (batch, hidden)

        # Layer norm + output projection
        context = self.layer_norm(context)
        forecast = self.fc(context)                      # (batch, output_dim)

        return forecast


class LSTMTrainer:
    """
    Training wrapper for LSTMPredictor.
    Handles data preparation, training loop, and evaluation.
    """

    def __init__(self, model: LSTMPredictor,
                 lr: float = 1e-3,
                 device: str = 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, patience=10, factor=0.5, verbose=False
        )
        self.train_losses = []
        self.val_losses = []

    def prepare_sequences(self, df, seq_len: int = 24) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sliding-window sequences from multi-day dataset.

        Args:
            df: DataFrame with columns [demand, solar, wind, hour, price]
            seq_len: Length of input sequence (default: 24 hours)

        Returns:
            X: Input sequences (N, seq_len, features)
            y: Target demand for next 24 hours (N, 24)
        """
        features = ['demand', 'solar', 'wind', 'hour', 'price']
        data = df[features].values.astype(np.float32)

        # Normalize
        data_mean = data.mean(axis=0)
        data_std = data.std(axis=0) + 1e-8
        data_norm = (data - data_mean) / data_std

        X, y = [], []
        for i in range(len(data) - seq_len - 24):
            X.append(data_norm[i:i + seq_len])
            # Target: next 24 hours of demand (normalized)
            y.append(data_norm[i + seq_len: i + seq_len + 24, 0])

        self.data_mean = data_mean
        self.data_std = data_std

        return np.array(X), np.array(y)

    def train(self, X: np.ndarray, y: np.ndarray,
              n_epochs: int = 50, batch_size: int = 32,
              val_split: float = 0.2) -> dict:
        """
        Train LSTM model on demand sequences.

        Returns:
            history: Dict with training/validation losses
        """
        # Train/val split
        n_val = int(len(X) * val_split)
        X_train, X_val = X[:-n_val], X[-n_val:]
        y_train, y_val = y[:-n_val], y[-n_val:]

        X_train_t = torch.FloatTensor(X_train).to(self.device)
        y_train_t = torch.FloatTensor(y_train).to(self.device)
        X_val_t = torch.FloatTensor(X_val).to(self.device)
        y_val_t = torch.FloatTensor(y_val).to(self.device)

        best_val_loss = float('inf')
        for epoch in range(n_epochs):
            self.model.train()
            # Mini-batch training
            indices = torch.randperm(len(X_train_t))
            epoch_loss = 0.0
            n_batches = 0
            for start in range(0, len(X_train_t), batch_size):
                batch_idx = indices[start:start + batch_size]
                xb, yb = X_train_t[batch_idx], y_train_t[batch_idx]

                pred = self.model(xb)
                loss = nn.HuberLoss()(pred, yb)

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1

            # Validation
            self.model.eval()
            with torch.no_grad():
                val_pred = self.model(X_val_t)
                val_loss = nn.HuberLoss()(val_pred, y_val_t).item()

            self.train_losses.append(epoch_loss / n_batches)
            self.val_losses.append(val_loss)
            self.scheduler.step(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss

            if (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch+1}/{n_epochs} | "
                      f"Train Loss: {self.train_losses[-1]:.4f} | "
                      f"Val Loss: {val_loss:.4f}")

        return {'train_losses': self.train_losses, 'val_losses': self.val_losses}

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Generate forecast for given input sequences."""
        self.model.eval()
        X_t = torch.FloatTensor(X).to(self.device)
        with torch.no_grad():
            pred = self.model(X_t).cpu().numpy()
        # De-normalize demand predictions
        return pred * self.data_std[0] + self.data_mean[0]

    def save(self, filepath: str):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        torch.save({
            'model_state': self.model.state_dict(),
            'data_mean': self.data_mean,
            'data_std': self.data_std,
        }, filepath)
        print(f"[LSTMTrainer] Model saved → {filepath}")
