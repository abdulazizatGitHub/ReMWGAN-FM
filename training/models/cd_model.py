import torch
from torch import nn
from torch.nn.utils.parametrizations import spectral_norm

from training import config
from training.utils import init_weights


class CDModel(nn.Module):
    """Shared critic (D) / classifier (C) network.

    v2 (Gap 3): when GAN_config.spectral_norm_heads is True, spectral normalization is
    applied to ALL affine layers, including both heads, as stated in the paper (Sec. IV-F).
    """

    def __init__(self, in_features: int, label_num: int):
        super().__init__()
        sn_heads = getattr(config.GAN_config, 'spectral_norm_heads', False)
        head_sn = spectral_norm if sn_heads else (lambda layer: layer)

        # Shared feature extraction body (F = output of this backbone)
        self.main_model = nn.Sequential(
            spectral_norm(nn.Linear(in_features, 1024)),
            nn.LeakyReLU(0.2),
            spectral_norm(nn.Linear(1024, 512)),
            nn.LeakyReLU(0.2),
            spectral_norm(nn.Linear(512, 128)),
            nn.LeakyReLU(0.2),
            spectral_norm(nn.Linear(128, 32)),
            nn.LeakyReLU(0.2),
            spectral_norm(nn.Linear(32, 16)),
            nn.LeakyReLU(0.2),
        )

        # Head 1: critic (Wasserstein score)
        self.d_last_layer = nn.Sequential(
            head_sn(nn.Linear(16, 1))
        )

        # Head 2: classifier (class logits)
        self.c_last_layer = nn.Sequential(
            head_sn(nn.Linear(16, 64)),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            head_sn(nn.Linear(64, label_num))
        )

        self.apply(init_weights)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.main_model(x)
        self.hidden_status = features
        critic_score = self.d_last_layer(features)
        class_logits = self.c_last_layer(features)
        return critic_score, class_logits
