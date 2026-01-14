import torch.nn as nn
import torch

class MultimodalFCNN(nn.Module):
    def __init__(self, image_emb_dim, protein_dim, clin_dim, hidden_dim_1=64, hidden_dim_2=16): # lets keep initially same values as in the version without clinical data
        super(MultimodalFCNN, self).__init__()
        # Total input dimension is the sum of all three embeddings
        total_dim = image_emb_dim + protein_dim + clin_dim
        self.fc = nn.Sequential(
            nn.Linear(total_dim, hidden_dim_1),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(hidden_dim_1, hidden_dim_2),
            nn.ReLU(),
            nn.Linear(hidden_dim_2, 1)
        )

    def forward(self, image_emb, protein_emb, clin_emb):
        # Concatenate Image + Protein + Clinical
        x = torch.cat((image_emb, protein_emb, clin_emb), dim=1)
        return self.fc(x).squeeze(dim=-1)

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

class ClinicalOnlyFCNN(nn.Module):
    def __init__(self, image_emb_dim, tabular_dim, hidden_dim_1=64, hidden_dim_2=16):
        super(ClinicalOnlyFCNN, self).__init__()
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