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

# class MultimodalFCNN_WithoutMidDim(nn.Module):
#     def __init__(
#         self,
#         image_emb_dim,
#         protein_dim,
#         clin_dim,
#         hidden_dim_1=HIDDEN_DIM_1,
#         hidden_dim_2=HIDDEN_DIM_2,
#         hidden_dim_3=HIDDEN_DIM_3,
#         hidden_dim_4=HIDDEN_DIM_4,
#         dropout_p=DROPOUT_P,
#     ):
#         super().__init__()
#         total_dim = image_emb_dim + protein_dim + clin_dim

#         layers = [
#             nn.Linear(total_dim, hidden_dim_1),
#             nn.LayerNorm(hidden_dim_1),
#             nn.ReLU(),
#             nn.Dropout(dropout_p),
#             nn.Linear(hidden_dim_1, hidden_dim_2),
#             nn.LayerNorm(hidden_dim_2),
#             nn.ReLU(),
#         ]

#         # Optional third hidden layer
#         if hidden_dim_3 is not None:
#             layers += [
#                 nn.Dropout(dropout_p),
#                 nn.Linear(hidden_dim_2, hidden_dim_3),
#                 nn.LayerNorm(hidden_dim_3),
#                 nn.ReLU(),
#             ]
#             last_dim = hidden_dim_3
#             # Optional fourth hidden layer (only if 3rd exists)
#             if hidden_dim_4 is not None:
#                 layers += [
#                     nn.Dropout(dropout_p),
#                     nn.Linear(last_dim, hidden_dim_4),
#                     nn.LayerNorm(hidden_dim_4),
#                     nn.ReLU(),
#                 ]
#                 last_dim = hidden_dim_4
#         else:
#             last_dim = hidden_dim_2

#         layers += [nn.Linear(last_dim, 1)]
#         self.fc = nn.Sequential(*layers)

#     def forward(self, image_emb, protein_emb, clin_emb):
#         x = torch.cat((image_emb, protein_emb, clin_emb), dim=1)
#         return self.fc(x).squeeze(dim=-1)

# class MultimodalFCNN_ConcatClinLastLayer(nn.Module):
#     def __init__(
#         self,
#         image_emb_dim,
#         protein_dim,
#         clin_dim,
#         hidden_dim_1=HIDDEN_DIM_1,
#         hidden_dim_2=HIDDEN_DIM_2,
#         hidden_dim_3=HIDDEN_DIM_3,
#         hidden_dim_4=HIDDEN_DIM_4,
#         dropout_p=DROPOUT_P,
#         img_mid_dim=32,
#         prot_mid_dim=16,
#     ):
#         super().__init__()

#         # --- Modality-specific heads (image & protein only) ---
#         self.img_head = nn.Sequential(
#             nn.Linear(image_emb_dim, img_mid_dim),
#             nn.LayerNorm(img_mid_dim),
#             nn.ReLU(),
#             nn.Dropout(dropout_p),
#         )

#         self.prot_head = nn.Sequential(
#             nn.Linear(protein_dim, prot_mid_dim),
#             nn.LayerNorm(prot_mid_dim),
#             nn.ReLU(),
#             nn.Dropout(dropout_p),
#         )

#         # --- Stage 1: fuse ONLY image+protein ---
#         fused_ip_dim = img_mid_dim + prot_mid_dim

#         layers = [
#             nn.Linear(fused_ip_dim, hidden_dim_1),
#             nn.LayerNorm(hidden_dim_1),
#             nn.ReLU(),
#         ]
#         last_dim = hidden_dim_1

#         if hidden_dim_2 is not None:
#             layers += [
#                 nn.Dropout(dropout_p),
#                 nn.Linear(last_dim, hidden_dim_2),
#                 nn.LayerNorm(hidden_dim_2),
#                 nn.ReLU(),
#             ]
#             last_dim = hidden_dim_2

#         if hidden_dim_3 is not None:
#             layers += [
#                 nn.Dropout(dropout_p),
#                 nn.Linear(last_dim, hidden_dim_3),
#                 nn.LayerNorm(hidden_dim_3),
#                 nn.ReLU(),
#             ]
#             last_dim = hidden_dim_3

#         if hidden_dim_4 is not None:
#             layers += [
#                 nn.Dropout(dropout_p),
#                 nn.Linear(last_dim, hidden_dim_4),
#                 nn.LayerNorm(hidden_dim_4),
#                 nn.ReLU(),
#             ]
#             last_dim = hidden_dim_4

#         self.fuse_ip = nn.Sequential(*layers)

#         # --- Stage 2: concat RAW clinical at the end, then output ---
#         self.out = nn.Linear(last_dim + clin_dim, 1)

#         # He (Kaiming) initialization for all Linear layers
#         self.apply(self._init_weights)

#     @staticmethod
#     def _init_weights(m):
#         if isinstance(m, nn.Linear):
#             nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
#             if m.bias is not None:
#                 nn.init.zeros_(m.bias)

#     def forward(self, image_emb, protein_emb, clin_emb):
#         img_feat = self.img_head(image_emb)
#         prot_feat = self.prot_head(protein_emb)

#         x_ip = torch.cat((img_feat, prot_feat), dim=1)
#         h = self.fuse_ip(x_ip)

#         h_all = torch.cat((h, clin_emb), dim=1)  # <-- concat clinical ONLY here
#         return self.out(h_all).squeeze(dim=-1)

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
        clin_mid_dim=None,
    ):
        super().__init__()

        self.img_head = nn.Sequential(
            nn.Linear(image_emb_dim, img_mid_dim),
            nn.LayerNorm(img_mid_dim),
            nn.ReLU(),
            nn.Dropout(dropout_p),
        )

        self.prot_head = nn.Sequential(
            nn.Linear(protein_dim, prot_mid_dim),
            nn.LayerNorm(prot_mid_dim),
            nn.ReLU(),
            nn.Dropout(dropout_p),
        )

        # self.clin_head = nn.Sequential(
        #     nn.Linear(clin_dim, clin_mid_dim),
        #     nn.LayerNorm(clin_mid_dim),
        #     nn.ReLU(),
        #     nn.Dropout(dropout_p),
        # )

        fused_dim = img_mid_dim + prot_mid_dim + clin_dim # clin_mid_dim

        layers = [
            nn.Linear(fused_dim, hidden_dim_1),
            nn.LayerNorm(hidden_dim_1),
            nn.ReLU(),
        ]

        last_dim = hidden_dim_1

        # Optional 2nd hidden layer
        if hidden_dim_2 is not None:
            layers += [
                nn.Dropout(dropout_p),
                nn.Linear(last_dim, hidden_dim_2),
                nn.LayerNorm(hidden_dim_2),
                nn.ReLU(),
            ]
            last_dim = hidden_dim_2

            if hidden_dim_3 is not None:
                layers += [
                    nn.Dropout(dropout_p),
                    nn.Linear(last_dim, hidden_dim_3),
                    nn.LayerNorm(hidden_dim_3),
                    nn.ReLU(),
                ]
                last_dim = hidden_dim_3

                if hidden_dim_4 is not None:
                    layers += [
                        nn.Dropout(dropout_p),
                        nn.Linear(last_dim, hidden_dim_4),
                        nn.LayerNorm(hidden_dim_4),
                        nn.ReLU(),
                    ]
                    last_dim = hidden_dim_4

        layers += [nn.Linear(last_dim, 1)]
        self.fc = nn.Sequential(*layers)

        # He (Kaiming) initialization for all Linear layers
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        # LayerNorm default init (weight=1, bias=0) is usually fine,
        # but you could set it explicitly if you want:
        # elif isinstance(m, nn.LayerNorm):
        #     nn.init.ones_(m.weight)
        #     nn.init.zeros_(m.bias)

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
        dropout_p,
        init_weights: bool = True,   # <-- added
    ):
        super().__init__()

        layers = [
            nn.Linear(fused_dim, hidden_dim_1),
            nn.LayerNorm(hidden_dim_1),
            nn.ReLU(),
        ]
        last_dim = hidden_dim_1

        if hidden_dim_2 is not None:
            layers += [
                nn.Dropout(dropout_p),
                nn.Linear(last_dim, hidden_dim_2),
                nn.LayerNorm(hidden_dim_2),
                nn.ReLU(),
            ]
            last_dim = hidden_dim_2

            if hidden_dim_3 is not None:
                layers += [
                    nn.Dropout(dropout_p),
                    nn.Linear(last_dim, hidden_dim_3),
                    nn.LayerNorm(hidden_dim_3),
                    nn.ReLU(),
                ]
                last_dim = hidden_dim_3

                if hidden_dim_4 is not None:
                    layers += [
                        nn.Dropout(dropout_p),
                        nn.Linear(last_dim, hidden_dim_4),
                        nn.LayerNorm(hidden_dim_4),
                        nn.ReLU(),
                    ]
                    last_dim = hidden_dim_4

        layers += [nn.Linear(last_dim, 1)]
        self.fc = nn.Sequential(*layers)

        if init_weights:             # <-- conditional
            self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)


class ImageOnlyFCNN(_BaseAblationFCNN):
    def __init__(
        self,
        image_emb_dim,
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
            dropout_p=dropout_p,
            init_weights=False,
        )

        self.img_head = nn.Sequential(
            nn.Linear(image_emb_dim, img_mid_dim),
            nn.LayerNorm(img_mid_dim),
            nn.ReLU(),
            nn.Dropout(dropout_p),
        )

        # Initialize BOTH fc and img_head once
        self.apply(self._init_weights)

    def forward(self, image_emb, protein_emb=None, clin_emb=None):
        if image_emb is None:
            raise ValueError("image_emb cannot be None for ImageOnlyFCNN")
        img_feat = self.img_head(image_emb)
        return self.fc(img_feat).squeeze(dim=-1)


class ProteinOnlyFCNN(_BaseAblationFCNN):
    def __init__(
        self,
        protein_dim,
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
            dropout_p=dropout_p,
            init_weights=False,
        )

        self.prot_head = nn.Sequential(
            nn.Linear(protein_dim, prot_mid_dim),
            nn.LayerNorm(prot_mid_dim),
            nn.ReLU(),
            nn.Dropout(dropout_p),
        )

        self.apply(self._init_weights)

    def forward(self, image_emb=None, protein_emb=None, clin_emb=None):
        if protein_emb is None:
            raise ValueError("protein_emb cannot be None for ProteinOnlyFCNN")
        prot_feat = self.prot_head(protein_emb)
        return self.fc(prot_feat).squeeze(dim=-1)


class ClinicalOnlyFCNN(_BaseAblationFCNN):
    def __init__(
        self,
        clin_dim,
        hidden_dim_1=HIDDEN_DIM_1,
        hidden_dim_2=HIDDEN_DIM_2,
        hidden_dim_3=HIDDEN_DIM_3,
        hidden_dim_4=HIDDEN_DIM_4,
        dropout_p=DROPOUT_P,
    ):
        super().__init__(
            fused_dim=clin_dim,
            hidden_dim_1=hidden_dim_1,
            hidden_dim_2=hidden_dim_2,
            hidden_dim_3=hidden_dim_3,
            hidden_dim_4=hidden_dim_4,
            dropout_p=dropout_p,
            init_weights=True,  # no extra head, so base init is enough
        )

    def forward(self, image_emb=None, protein_emb=None, clin_emb=None):
        if clin_emb is None:
            raise ValueError("clin_emb cannot be None for ClinicalOnlyFCNN")
        return self.fc(clin_emb).squeeze(dim=-1)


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
#             nn.ReLU(),
#             nn.Dropout(dropout_p),
#             nn.Linear(hidden_dim_1, hidden_dim_2),
#             nn.ReLU(),
#         ]

#         if hidden_dim_3 is not None:
#             layers += [
#                 nn.Dropout(dropout_p),
#                 nn.Linear(hidden_dim_2, hidden_dim_3),
#                 nn.ReLU(),
#             ]
#             last_dim = hidden_dim_3
#             # Optional fourth hidden layer (only if 3rd exists)
#             if hidden_dim_4 is not None:
#                 layers += [
#                     nn.Dropout(dropout_p),
#                     nn.Linear(last_dim, hidden_dim_4),
#                     nn.ReLU(),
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
#             nn.ReLU(),
#             nn.Dropout(dropout_p),
#             nn.Linear(hidden_dim_1, hidden_dim_2),
#             nn.ReLU(),
#         ]

#         if hidden_dim_3 is not None:
#             layers += [
#                 nn.Dropout(dropout_p),
#                 nn.Linear(hidden_dim_2, hidden_dim_3),
#                 nn.ReLU(),
#             ]
#             last_dim = hidden_dim_3
#             # Optional fourth hidden layer (only if 3rd exists)
#             if hidden_dim_4 is not None:
#                 layers += [
#                     nn.Dropout(dropout_p),
#                     nn.Linear(last_dim, hidden_dim_4),
#                     nn.ReLU(),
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
#             nn.ReLU(),
#             nn.Dropout(dropout_p),
#             nn.Linear(hidden_dim_1, hidden_dim_2),
#             nn.ReLU(),
#         ]

#         if hidden_dim_3 is not None:
#             layers += [
#                 nn.Dropout(dropout_p),
#                 nn.Linear(hidden_dim_2, hidden_dim_3),
#                 nn.ReLU(),
#             ]
#             last_dim = hidden_dim_3
#             # Optional fourth hidden layer (only if 3rd exists)
#             if hidden_dim_4 is not None:
#                 layers += [
#                     nn.Dropout(dropout_p),
#                     nn.Linear(last_dim, hidden_dim_4),
#                     nn.ReLU(),
#                 ]
#                 last_dim = hidden_dim_4
#         else:
#             last_dim = hidden_dim_2

#         layers += [nn.Linear(last_dim, 1)]
#         self.fc = nn.Sequential(*layers)

#     def forward(self, image_emb, tabular):
#         return self.fc(tabular).squeeze(dim=-1)