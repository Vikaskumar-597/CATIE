import torch
import torch.nn as nn

class FTTransformer(nn.Module):
    """Compact FT-Transformer-style encoder for numerical tabular features."""
    def __init__(self, input_dim, num_classes, d_token=64,
                 n_heads=4, n_layers=3, dropout=0.1):
        super().__init__()
        if d_token % n_heads != 0:
            raise ValueError("d_token must be divisible by n_heads")

        self.feature_weight = nn.Parameter(
            torch.randn(input_dim, d_token) * 0.02
        )
        self.feature_bias = nn.Parameter(torch.zeros(input_dim, d_token))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_token))

        layer = nn.TransformerEncoderLayer(
            d_model=d_token,
            nhead=n_heads,
            dim_feedforward=d_token * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_token)
        self.classifier = nn.Sequential(
            nn.Linear(d_token, d_token),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_token, num_classes),
        )

    def forward(self, x):
        tokens = x.unsqueeze(-1) * self.feature_weight + self.feature_bias
        cls = self.cls_token.expand(x.size(0), -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)
        encoded = self.transformer(tokens)
        return self.classifier(self.norm(encoded[:, 0]))
