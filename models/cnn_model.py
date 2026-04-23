import torch
import torch.nn as nn

# =========================
# MODEL: 1D CNN expects (batch_size, channels, length)  N = sum of all training participants ke windows
# =========================
class CNN1D(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv1d(2, 16, kernel_size=5, padding=2),  # Input: (N,2,L)   Output:(N,16,L)   N: Number of windows   L: length of each window (time steps inside it)
            nn.ReLU(),
            nn.MaxPool1d(2), # Reduces L to L/2   Output: (N,16,L/2)

            nn.Conv1d(16, 32, kernel_size=5, padding=2), # Input: (N,16,L/2)   Output:(N,32,L/2)
            nn.ReLU(),
            nn.MaxPool1d(2) # Reduces L/2 to L/4     Output: (N,32,L/4) =(N,32,60) Flatten: (N,32*60)=(N,1920)
        )

        self.fc = nn.Sequential(
            nn.Linear(32 * 60, 64),  # 240 → /2 → /2 = 60
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        x = self.conv(x) # apply convolution layers
        x = x.view(x.size(0), -1)  # flatten   x.size(0): N
        return self.fc(x) # apply fc layer for final_prediction