import torch.nn as nn
import torch

class MultimodalFCNN(nn.Module):
    def __init__(self, image_emb_dim, tabular_dim, hidden_dim_1=64, hidden_dim_2=16):
        super(MultimodalFCNN, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(image_emb_dim + tabular_dim, hidden_dim_1),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(hidden_dim_1, hidden_dim_2),
            nn.ReLU(),
            nn.Linear(hidden_dim_2, 1)  # Binary classification
        )

    def forward(self, image_emb, tabular):
        x = torch.cat((image_emb, tabular), dim=1)
        return self.fc(x).squeeze(dim=-1)  # Output shape: [batch]

class ImageOnlyFCNN(nn.Module):
    def __init__(self, image_emb_dim, tabular_dim, hidden_dim_1=64, hidden_dim_2=16):
        super(ImageOnlyFCNN, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(image_emb_dim, hidden_dim_1),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(hidden_dim_1, hidden_dim_2),
            nn.ReLU(),
            nn.Linear(hidden_dim_2, 1)  # Binary classification
        )

    def forward(self, image_emb, tabular):
        return self.fc(image_emb).squeeze(dim=-1)  # Output shape: [batch]

class ProteinOnlyFCNN(nn.Module):
    def __init__(self, image_emb_dim, tabular_dim, hidden_dim_1=64, hidden_dim_2=16):
        super(ProteinOnlyFCNN, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(tabular_dim, hidden_dim_1),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(hidden_dim_1, hidden_dim_2),
            nn.ReLU(),
            nn.Linear(hidden_dim_2, 1)  # Binary classification
        )

    def forward(self, image_emb, tabular):
        return self.fc(tabular).squeeze(dim=-1)  # Output shape: [batch]