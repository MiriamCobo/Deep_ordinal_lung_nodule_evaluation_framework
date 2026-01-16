import torch.nn as nn
import torch

# --------------------
# Shared hyperparams
# --------------------
HIDDEN_DIM_1 = 128
HIDDEN_DIM_2 = 64
HIDDEN_DIM_3 = 32   # set to an int (e.g., 8) if you want a 3rd layer by default
HIDDEN_DIM_4 = 16
DROPOUT_P = 0.25

class MultimodalFCNN(nn.Module):
    def __init__(
        self,
        image_emb_dim,
        protein_dim,
        clin_dim,
        hidden_dim_1=HIDDEN_DIM_1,
        hidden_dim_2=HIDDEN_DIM_2,
        hidden_dim_3=HIDDEN_DIM_3,
        hidden_dim_4=HIDDEN_DIM_4,
        dropout_p=DROPOUT_P,
    ):
        super().__init__()
        total_dim = image_emb_dim + protein_dim + clin_dim

        layers = [
            nn.Linear(total_dim, hidden_dim_1),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim_1, hidden_dim_2),
            nn.ReLU(),
        ]

        # Optional third hidden layer
        if hidden_dim_3 is not None:
            layers += [
                nn.Dropout(dropout_p),
                nn.Linear(hidden_dim_2, hidden_dim_3),
                nn.ReLU(),
            ]
            last_dim = hidden_dim_3
            # Optional fourth hidden layer (only if 3rd exists)
            if hidden_dim_4 is not None:
                layers += [
                    nn.Dropout(dropout_p),
                    nn.Linear(last_dim, hidden_dim_4),
                    nn.ReLU(),
                ]
                last_dim = hidden_dim_4
        else:
            last_dim = hidden_dim_2

        layers += [nn.Linear(last_dim, 1)]
        self.fc = nn.Sequential(*layers)

    def forward(self, image_emb, protein_emb, clin_emb):
        x = torch.cat((image_emb, protein_emb, clin_emb), dim=1)
        return self.fc(x).squeeze(dim=-1)


class ImageOnlyFCNN(nn.Module):
    def __init__(
        self,
        image_emb_dim,
        tabular_dim,
        hidden_dim_1=HIDDEN_DIM_1,
        hidden_dim_2=HIDDEN_DIM_2,
        hidden_dim_3=HIDDEN_DIM_3,
        hidden_dim_4=HIDDEN_DIM_4,
        dropout_p=DROPOUT_P,
    ):
        super().__init__()

        layers = [
            nn.Linear(image_emb_dim, hidden_dim_1),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim_1, hidden_dim_2),
            nn.ReLU(),
        ]

        if hidden_dim_3 is not None:
            layers += [
                nn.Dropout(dropout_p),
                nn.Linear(hidden_dim_2, hidden_dim_3),
                nn.ReLU(),
            ]
            last_dim = hidden_dim_3
            # Optional fourth hidden layer (only if 3rd exists)
            if hidden_dim_4 is not None:
                layers += [
                    nn.Dropout(dropout_p),
                    nn.Linear(last_dim, hidden_dim_4),
                    nn.ReLU(),
                ]
                last_dim = hidden_dim_4
        else:
            last_dim = hidden_dim_2

        layers += [nn.Linear(last_dim, 1)]
        self.fc = nn.Sequential(*layers)

    def forward(self, image_emb, tabular):
        return self.fc(image_emb).squeeze(dim=-1)


class ProteinOnlyFCNN(nn.Module):
    def __init__(
        self,
        image_emb_dim,
        tabular_dim,
        hidden_dim_1=HIDDEN_DIM_1,
        hidden_dim_2=HIDDEN_DIM_2,
        hidden_dim_3=HIDDEN_DIM_3,
        hidden_dim_4=HIDDEN_DIM_4,
        dropout_p=DROPOUT_P,
    ):
        super().__init__()

        layers = [
            nn.Linear(tabular_dim, hidden_dim_1),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim_1, hidden_dim_2),
            nn.ReLU(),
        ]

        if hidden_dim_3 is not None:
            layers += [
                nn.Dropout(dropout_p),
                nn.Linear(hidden_dim_2, hidden_dim_3),
                nn.ReLU(),
            ]
            last_dim = hidden_dim_3
            # Optional fourth hidden layer (only if 3rd exists)
            if hidden_dim_4 is not None:
                layers += [
                    nn.Dropout(dropout_p),
                    nn.Linear(last_dim, hidden_dim_4),
                    nn.ReLU(),
                ]
                last_dim = hidden_dim_4
        else:
            last_dim = hidden_dim_2

        layers += [nn.Linear(last_dim, 1)]
        self.fc = nn.Sequential(*layers)

    def forward(self, image_emb, tabular):
        return self.fc(tabular).squeeze(dim=-1)


class ClinicalOnlyFCNN(nn.Module):
    def __init__(
        self,
        image_emb_dim,
        tabular_dim,
        hidden_dim_1=HIDDEN_DIM_1,
        hidden_dim_2=HIDDEN_DIM_2,
        hidden_dim_3=HIDDEN_DIM_3,
        hidden_dim_4=HIDDEN_DIM_4,
        dropout_p=DROPOUT_P,
    ):
        super().__init__()

        layers = [
            nn.Linear(tabular_dim, hidden_dim_1),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim_1, hidden_dim_2),
            nn.ReLU(),
        ]

        if hidden_dim_3 is not None:
            layers += [
                nn.Dropout(dropout_p),
                nn.Linear(hidden_dim_2, hidden_dim_3),
                nn.ReLU(),
            ]
            last_dim = hidden_dim_3
            # Optional fourth hidden layer (only if 3rd exists)
            if hidden_dim_4 is not None:
                layers += [
                    nn.Dropout(dropout_p),
                    nn.Linear(last_dim, hidden_dim_4),
                    nn.ReLU(),
                ]
                last_dim = hidden_dim_4
        else:
            last_dim = hidden_dim_2

        layers += [nn.Linear(last_dim, 1)]
        self.fc = nn.Sequential(*layers)

    def forward(self, image_emb, tabular):
        return self.fc(tabular).squeeze(dim=-1)