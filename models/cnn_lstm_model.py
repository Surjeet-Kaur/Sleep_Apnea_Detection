import torch
import torch.nn as nn


class CNN_LSTM(nn.Module):
    def __init__(self):
        super(CNN_LSTM, self).__init__()

        # =========================
        # CNN BLOCK
        # =========================
        self.cnn = nn.Sequential(
            nn.Conv1d(in_channels=2, out_channels=16, kernel_size=3, padding=1), # Input: (N,2,240)   Output:(N,16,240) 
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2), # Output:(N,16,120) 

            nn.Conv1d(16, 32, kernel_size=3, padding=1), # Input: (N,16,120)   Output:(N,32,120) 
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2) # Output:(N,32,60) 
        )

        # =========================
        # LSTM BLOCK
        # =========================
        self.lstm = nn.LSTM(
            input_size=32,   # must match CNN output channels
            hidden_size=64,
            num_layers=1,
            batch_first=True
        )

        # =========================
        # CLASSIFIER
        # =========================
        self.fc = nn.Linear(64, 1)  # Binary classification


    def forward(self, x):
        """
        x shape from Dataset:
        (batch, 2, 240)
        """

        # =========================
        # CNN expects: (batch, channels, seq_len)
        # Already correct → no permute needed here
        # =========================
        x = self.cnn(x)
        # shape: (batch, 32, seq_len/4) → (batch, 32, 60)

        # =========================
        # LSTM expects: (batch, seq_len, features)
        # =========================
        x = x.permute(0, 2, 1)
        # shape: (batch, 60, 32)

        # =========================
        # LSTM forward
        # =========================
        _, (h, _) = self.lstm(x)  # h → (num_layers, batch, hidden_size)

        # last hidden state
        x = h[-1]   # shape: (batch, 64)

        # =========================
        # Fully connected
        # =========================
        x = self.fc(x)  # (batch, 1)

        return x