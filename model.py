# MODELS

import torch
from torch import nn


# MLP

class MLP(nn.Module):
    def __init__(self, n_features, hidden=128, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden),     nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(1)


# FEATURE TOKENIZER

class FeatureTokenizer(nn.Module):
    def __init__(self, n_num, cat_sizes, d_model):
        super().__init__()
        self.n_num     = n_num
        self.cat_sizes = list(cat_sizes)
        self.num_weight = nn.Parameter(torch.randn(n_num, d_model) / d_model ** 0.5)
        self.num_bias   = nn.Parameter(torch.zeros(n_num, d_model))
        self.cat_embed = nn.ModuleList([nn.Linear(size, d_model) for size in self.cat_sizes])

    def forward(self, x):
        x_num  = x[:, :self.n_num]
        tokens = [x_num.unsqueeze(2) * self.num_weight + self.num_bias]
        start  = self.n_num
        for size, embed in zip(self.cat_sizes, self.cat_embed):
            tokens.append(embed(x[:, start:start + size]).unsqueeze(1))
            start += size
        return torch.cat(tokens, dim=1)

# FT-TRANSFORMER
class FTTransformer(nn.Module):
    def __init__(self, n_num, cat_sizes, d_model=32, n_heads=4, n_layers=2, dropout=0.1):
        super().__init__()
        self.tokenizer = FeatureTokenizer(n_num, cat_sizes, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=d_model * 2,
                                           dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.ReLU(), nn.Linear(d_model, 1))

    def forward(self, x):
        tokens = self.tokenizer(x)
        cls    = self.cls.expand(len(x), -1, -1)
        h      = self.encoder(torch.cat([cls, tokens], dim=1))
        return self.head(h[:, 0]).squeeze(1)