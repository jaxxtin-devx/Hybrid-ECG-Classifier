"""
Three architectures sharing the same CNN backbone, so the comparison in
train.py isolates the effect of the temporal-modeling head:

    CNNOnly          — CNN backbone -> global pool -> classifier
    CNNRNN           — CNN backbone -> BiLSTM over the feature sequence -> classifier
    CNNTransformer    — CNN backbone -> Transformer encoder over the feature
                        sequence -> classifier

Why share the backbone: if each architecture used a totally different CNN,
you couldn't tell whether a performance difference came from the temporal
head or from unrelated backbone changes. Keeping the backbone identical is
what makes this a legitimate ablation study instead of just "I tried three
models and one was best."
"""

import torch
import torch.nn as nn


class CNNBackbone(nn.Module):
    """1D CNN feature extractor. Outputs a sequence of feature vectors
    (not a single pooled vector) so the RNN/Transformer heads have
    something temporal to operate on."""

    def __init__(self, in_channels: int = 1, channels=(16, 32, 64)):
        super().__init__()
        layers = []
        c_in = in_channels
        for c_out in channels:
            layers += [
                nn.Conv1d(c_in, c_out, kernel_size=7, padding=3),
                nn.BatchNorm1d(c_out),
                nn.ReLU(),
                nn.MaxPool1d(2),
            ]
            c_in = c_out
        self.net = nn.Sequential(*layers)
        self.out_channels = c_in

    def forward(self, x):
        # x: (B, 1, L) -> (B, C, L') -> (B, L', C) for sequence-style heads
        feats = self.net(x)
        return feats.transpose(1, 2)


class CNNOnly(nn.Module):
    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.backbone = CNNBackbone()
        self.classifier = nn.Sequential(
            nn.Linear(self.backbone.out_channels, 32), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        feats = self.backbone(x)          # (B, L', C)
        pooled = feats.mean(dim=1)        # global average pool over time
        return self.classifier(pooled)

    def feature_map(self, x):
        """Exposed for Grad-CAM: the pre-pooling conv feature map."""
        return self.backbone.net(x)       # (B, C, L')


class CNNRNN(nn.Module):
    def __init__(self, num_classes: int = 2, hidden: int = 32):
        super().__init__()
        self.backbone = CNNBackbone()
        self.rnn = nn.LSTM(self.backbone.out_channels, hidden, batch_first=True, bidirectional=True)
        self.classifier = nn.Sequential(
            nn.Linear(hidden * 2, 32), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        feats = self.backbone(x)                # (B, L', C)
        out, (h_n, _) = self.rnn(feats)          # out: (B, L', 2*hidden)
        last = torch.cat([h_n[-2], h_n[-1]], dim=-1)  # concat final fwd/bwd hidden states
        return self.classifier(last)

    def feature_map(self, x):
        return self.backbone.net(x)


class CNNTransformer(nn.Module):
    def __init__(self, num_classes: int = 2, n_heads: int = 4, n_layers: int = 2, ff_dim: int = 128):
        super().__init__()
        self.backbone = CNNBackbone()
        d_model = self.backbone.out_channels
        # d_model must be divisible by n_heads
        assert d_model % n_heads == 0, "backbone out_channels must be divisible by n_heads"
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=ff_dim, batch_first=True, dropout=0.2,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 32), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        feats = self.backbone(x)                          # (B, L', C)
        cls = self.cls_token.expand(feats.size(0), -1, -1)  # (B, 1, C)
        seq = torch.cat([cls, feats], dim=1)               # prepend CLS token
        encoded = self.encoder(seq)
        cls_out = encoded[:, 0, :]                          # attend-pooled representation
        return self.classifier(cls_out)

    def feature_map(self, x):
        return self.backbone.net(x)


MODEL_REGISTRY = {
    "cnn_only": CNNOnly,
    "cnn_rnn": CNNRNN,
    "cnn_transformer": CNNTransformer,
}
