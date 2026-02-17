import torch.nn as nn
import torch

# --------------------
# Shared hyperparams
# --------------------
HIDDEN_DIM_1 = 32
HIDDEN_DIM_2 = 16
HIDDEN_DIM_3 = None
HIDDEN_DIM_4 = None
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
        img_mid_dim=32,
        prot_mid_dim=16,
        # clin_mid_dim=8,
    ):
        super().__init__()

        self.img_head = nn.Sequential(
            nn.Linear(image_emb_dim, img_mid_dim),
            # nn.LayerNorm(img_mid_dim),
            nn.SiLU(),
            nn.Dropout(dropout_p),
        )

        self.prot_head = nn.Sequential(
            nn.Linear(protein_dim, prot_mid_dim),
            # nn.LayerNorm(prot_mid_dim),
            nn.SiLU(),
            nn.Dropout(dropout_p),
        )

        # self.clin_head = nn.Sequential(
        #     nn.Linear(clin_dim, clin_mid_dim),
        #     # nn.LayerNorm(clin_mid_dim),
        #     nn.SiLU(),
        #     # nn.Dropout(dropout_p),
        # )

        fused_dim = img_mid_dim + prot_mid_dim + clin_dim # clin_mid_dim

        layers = [
            nn.Linear(fused_dim, hidden_dim_1),
            nn.LayerNorm(hidden_dim_1),
            nn.SiLU(),
        ]

        last_dim = hidden_dim_1

        # Optional 2nd hidden layer
        if hidden_dim_2 is not None:
            layers += [
                nn.Dropout(dropout_p),
                nn.Linear(last_dim, hidden_dim_2),
                # nn.LayerNorm(hidden_dim_2),
                nn.SiLU(),
            ]
            last_dim = hidden_dim_2

            if hidden_dim_3 is not None:
                layers += [
                    nn.Dropout(dropout_p),
                    nn.Linear(last_dim, hidden_dim_3),
                    # nn.LayerNorm(hidden_dim_3),
                    nn.SiLU(),
                ]
                last_dim = hidden_dim_3

                if hidden_dim_4 is not None:
                    layers += [
                        nn.Dropout(dropout_p),
                        nn.Linear(last_dim, hidden_dim_4),
                        # nn.LayerNorm(hidden_dim_4),
                        nn.SiLU(),
                    ]
                    last_dim = hidden_dim_4

        layers += [nn.Linear(last_dim, 1)]
        self.fc = nn.Sequential(*layers)

    def forward(self, image_emb, protein_emb, clin_emb):
        img_feat = self.img_head(image_emb)
        prot_feat = self.prot_head(protein_emb)
        clin_feat = clin_emb # self.clin_head(clin_emb)

        x = torch.cat((img_feat, prot_feat, clin_feat), dim=1)
        return self.fc(x).squeeze(dim=-1)


class _BaseAblationFCNN(nn.Module):
    """Common fc builder + init to exactly match MultimodalFCNN."""
    def __init__(
        self,
        fused_dim: int,
        hidden_dim_1,
        hidden_dim_2,
        hidden_dim_3,
        hidden_dim_4,
        dropout_p
    ):
        super().__init__()

        layers = [
            nn.Linear(fused_dim, hidden_dim_1),
            nn.LayerNorm(hidden_dim_1),
            nn.SiLU(),
        ]
        last_dim = hidden_dim_1

        if hidden_dim_2 is not None:
            layers += [
                nn.Dropout(dropout_p),
                nn.Linear(last_dim, hidden_dim_2),
                # nn.LayerNorm(hidden_dim_2),
                nn.SiLU(),
            ]
            last_dim = hidden_dim_2

            if hidden_dim_3 is not None:
                layers += [
                    nn.Dropout(dropout_p),
                    nn.Linear(last_dim, hidden_dim_3),
                    # nn.LayerNorm(hidden_dim_3),
                    nn.SiLU(),
                ]
                last_dim = hidden_dim_3

                if hidden_dim_4 is not None:
                    layers += [
                        nn.Dropout(dropout_p),
                        nn.Linear(last_dim, hidden_dim_4),
                        # nn.LayerNorm(hidden_dim_4),
                        nn.SiLU(),
                    ]
                    last_dim = hidden_dim_4

        layers += [nn.Linear(last_dim, 1)]
        self.fc = nn.Sequential(*layers)

# class ImageOnlyFCNN(nn.Module):
#     def __init__(self, image_emb_dim, protein_emb, clin_emb, hidden_dim_1=32, hidden_dim_2=16):
#         super(ImageOnlyFCNN, self).__init__()
#         self.fc = nn.Sequential(
#             nn.Linear(image_emb_dim, hidden_dim_1),
#             nn.SiLU(),
#             nn.Dropout(0.25),
#             nn.Linear(hidden_dim_1, hidden_dim_2),
#             nn.SiLU(),
#             nn.Linear(hidden_dim_2, 1)  # Binary classification
#         )
#     def forward(self, image_emb, protein_emb=None, clin_emb=None):
#         return self.fc(image_emb).squeeze(dim=-1)  # Output shape: [batch]

class ImageOnlyFCNN(_BaseAblationFCNN):
    def __init__(
        self,
        hidden_dim_1=HIDDEN_DIM_1,
        hidden_dim_2=HIDDEN_DIM_2,
        hidden_dim_3=HIDDEN_DIM_3,
        hidden_dim_4=HIDDEN_DIM_4,
        dropout_p=DROPOUT_P,
        img_mid_dim=32,
    ):
        # Build fc first, but do NOT init yet (we want to init after head exists too)
        super().__init__(
            fused_dim=img_mid_dim,
            hidden_dim_1=hidden_dim_1,
            hidden_dim_2=hidden_dim_2,
            hidden_dim_3=hidden_dim_3,
            hidden_dim_4=hidden_dim_4,
            dropout_p=dropout_p
        )

        self.img_head = nn.Sequential(
            nn.Linear(image_emb_dim, img_mid_dim),
            # nn.LayerNorm(img_mid_dim),
            nn.SiLU(),
            nn.Dropout(dropout_p),
        )

    def forward(self, image_emb, protein_emb=None, clin_emb=None):
        if image_emb is None:
            raise ValueError("image_emb cannot be None for ImageOnlyFCNN")
        img_feat = self.img_head(image_emb)
        return self.fc(img_feat).squeeze(dim=-1)


class ProteinOnlyFCNN(_BaseAblationFCNN):
    def __init__(
        self,
        hidden_dim_1=HIDDEN_DIM_1,
        hidden_dim_2=HIDDEN_DIM_2,
        hidden_dim_3=HIDDEN_DIM_3,
        hidden_dim_4=HIDDEN_DIM_4,
        dropout_p=DROPOUT_P,
        prot_mid_dim=16,
    ):
        super().__init__(
            fused_dim=prot_mid_dim,
            hidden_dim_1=hidden_dim_1,
            hidden_dim_2=hidden_dim_2,
            hidden_dim_3=hidden_dim_3,
            hidden_dim_4=hidden_dim_4,
            dropout_p=dropout_p
        )

        self.prot_head = nn.Sequential(
            nn.Linear(protein_dim, prot_mid_dim),
            # nn.LayerNorm(prot_mid_dim),
            nn.SiLU(),
            nn.Dropout(dropout_p),
        )

    def forward(self, image_emb=None, protein_emb=None, clin_emb=None):
        if protein_emb is None:
            raise ValueError("protein_emb cannot be None for ProteinOnlyFCNN")
        prot_feat = self.prot_head(protein_emb)
        return self.fc(prot_feat).squeeze(dim=-1)


class ClinicalOnlyFCNN(_BaseAblationFCNN):
    def __init__(
        self,
        hidden_dim_1=HIDDEN_DIM_1,
        hidden_dim_2=HIDDEN_DIM_2,
        hidden_dim_3=HIDDEN_DIM_3,
        hidden_dim_4=HIDDEN_DIM_4,
        dropout_p=DROPOUT_P,
        clin_mid_dim=8
    ):
        super().__init__(
            fused_dim=clin_mid_dim,
            hidden_dim_1=hidden_dim_1,
            hidden_dim_2=hidden_dim_2,
            hidden_dim_3=hidden_dim_3,
            hidden_dim_4=hidden_dim_4,
            dropout_p=dropout_p
        )

        self.clin_head = nn.Sequential( # REVISAR ESTO
            nn.Linear(protein_dim, prot_mid_dim),
            # nn.LayerNorm(prot_mid_dim),
            nn.SiLU(),
            nn.Dropout(dropout_p),
        )

    def forward(self, image_emb=None, protein_emb=None, clin_emb=None):
        if clin_emb is None:
            raise ValueError("clin_emb cannot be None for ClinicalOnlyFCNN")
        return self.fc(clin_emb).squeeze(dim=-1)

class ImageProteinFCNN(nn.Module):
    def __init__(
        self,
        image_emb_dim,
        protein_dim,
        clin_dim=None,          # kept only for API compatibility (ignored)
        hidden_dim_1=HIDDEN_DIM_1,
        hidden_dim_2=HIDDEN_DIM_2,
        hidden_dim_3=HIDDEN_DIM_3,
        hidden_dim_4=HIDDEN_DIM_4,
        dropout_p=DROPOUT_P,
        img_mid_dim=32,
        prot_mid_dim=16,
    ):
        super().__init__()

        self.img_head = nn.Sequential(
            nn.Linear(image_emb_dim, img_mid_dim),
            nn.SiLU(),
            nn.Dropout(dropout_p),
        )

        self.prot_head = nn.Sequential(
            nn.Linear(protein_dim, prot_mid_dim),
            nn.SiLU(),
            nn.Dropout(dropout_p),
        )

        # No clinical branch
        fused_dim = img_mid_dim + prot_mid_dim

        layers = [
            nn.Linear(fused_dim, hidden_dim_1),
            nn.LayerNorm(hidden_dim_1),
            nn.SiLU(),
        ]
        last_dim = hidden_dim_1

        if hidden_dim_2 is not None:
            layers += [
                nn.Dropout(dropout_p),
                nn.Linear(last_dim, hidden_dim_2),
                nn.SiLU(),
            ]
            last_dim = hidden_dim_2

            if hidden_dim_3 is not None:
                layers += [
                    nn.Dropout(dropout_p),
                    nn.Linear(last_dim, hidden_dim_3),
                    nn.SiLU(),
                ]
                last_dim = hidden_dim_3

                if hidden_dim_4 is not None:
                    layers += [
                        nn.Dropout(dropout_p),
                        nn.Linear(last_dim, hidden_dim_4),
                        nn.SiLU(),
                    ]
                    last_dim = hidden_dim_4

        layers += [nn.Linear(last_dim, 1)]
        self.fc = nn.Sequential(*layers)

    def forward(self, image_emb, protein_emb, clin_emb=None):
        img_feat = self.img_head(image_emb)
        prot_feat = self.prot_head(protein_emb)

        x = torch.cat((img_feat, prot_feat), dim=1)
        return self.fc(x).squeeze(dim=-1)

# class ImageOnlyFCNN(nn.Module):
#     def __init__(
#         self,
#         image_emb_dim,
#         tabular_dim,
#         hidden_dim_1=HIDDEN_DIM_1,
#         hidden_dim_2=HIDDEN_DIM_2,
#         hidden_dim_3=HIDDEN_DIM_3,
#         hidden_dim_4=HIDDEN_DIM_4,
#         dropout_p=DROPOUT_P,
#     ):
#         super().__init__()

#         layers = [
#             nn.Linear(image_emb_dim, hidden_dim_1),
#             nn.SiLU(),
#             nn.Dropout(dropout_p),
#             nn.Linear(hidden_dim_1, hidden_dim_2),
#             nn.SiLU(),
#         ]

#         if hidden_dim_3 is not None:
#             layers += [
#                 nn.Dropout(dropout_p),
#                 nn.Linear(hidden_dim_2, hidden_dim_3),
#                 nn.SiLU(),
#             ]
#             last_dim = hidden_dim_3
#             # Optional fourth hidden layer (only if 3rd exists)
#             if hidden_dim_4 is not None:
#                 layers += [
#                     nn.Dropout(dropout_p),
#                     nn.Linear(last_dim, hidden_dim_4),
#                     nn.SiLU(),
#                 ]
#                 last_dim = hidden_dim_4
#         else:
#             last_dim = hidden_dim_2

#         layers += [nn.Linear(last_dim, 1)]
#         self.fc = nn.Sequential(*layers)

#     def forward(self, image_emb, tabular):
#         return self.fc(image_emb).squeeze(dim=-1)


# class ProteinOnlyFCNN(nn.Module):
#     def __init__(
#         self,
#         image_emb_dim,
#         tabular_dim,
#         hidden_dim_1=HIDDEN_DIM_1,
#         hidden_dim_2=HIDDEN_DIM_2,
#         hidden_dim_3=HIDDEN_DIM_3,
#         hidden_dim_4=HIDDEN_DIM_4,
#         dropout_p=DROPOUT_P,
#     ):
#         super().__init__()

#         layers = [
#             nn.Linear(tabular_dim, hidden_dim_1),
#             nn.SiLU(),
#             nn.Dropout(dropout_p),
#             nn.Linear(hidden_dim_1, hidden_dim_2),
#             nn.SiLU(),
#         ]

#         if hidden_dim_3 is not None:
#             layers += [
#                 nn.Dropout(dropout_p),
#                 nn.Linear(hidden_dim_2, hidden_dim_3),
#                 nn.SiLU(),
#             ]
#             last_dim = hidden_dim_3
#             # Optional fourth hidden layer (only if 3rd exists)
#             if hidden_dim_4 is not None:
#                 layers += [
#                     nn.Dropout(dropout_p),
#                     nn.Linear(last_dim, hidden_dim_4),
#                     nn.SiLU(),
#                 ]
#                 last_dim = hidden_dim_4
#         else:
#             last_dim = hidden_dim_2

#         layers += [nn.Linear(last_dim, 1)]
#         self.fc = nn.Sequential(*layers)

#     def forward(self, image_emb, tabular):
#         return self.fc(tabular).squeeze(dim=-1)


# class ClinicalOnlyFCNN(nn.Module):
#     def __init__(
#         self,
#         image_emb_dim,
#         tabular_dim,
#         hidden_dim_1=HIDDEN_DIM_1,
#         hidden_dim_2=HIDDEN_DIM_2,
#         hidden_dim_3=HIDDEN_DIM_3,
#         hidden_dim_4=HIDDEN_DIM_4,
#         dropout_p=DROPOUT_P,
#     ):
#         super().__init__()

#         layers = [
#             nn.Linear(tabular_dim, hidden_dim_1),
#             nn.SiLU(),
#             nn.Dropout(dropout_p),
#             nn.Linear(hidden_dim_1, hidden_dim_2),
#             nn.SiLU(),
#         ]

#         if hidden_dim_3 is not None:
#             layers += [
#                 nn.Dropout(dropout_p),
#                 nn.Linear(hidden_dim_2, hidden_dim_3),
#                 nn.SiLU(),
#             ]
#             last_dim = hidden_dim_3
#             # Optional fourth hidden layer (only if 3rd exists)
#             if hidden_dim_4 is not None:
#                 layers += [
#                     nn.Dropout(dropout_p),
#                     nn.Linear(last_dim, hidden_dim_4),
#                     nn.SiLU(),
#                 ]
#                 last_dim = hidden_dim_4
#         else:
#             last_dim = hidden_dim_2

#         layers += [nn.Linear(last_dim, 1)]
#         self.fc = nn.Sequential(*layers)

#     def forward(self, image_emb, tabular):
#         return self.fc(tabular).squeeze(dim=-1)