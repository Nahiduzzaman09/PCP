import torch
from torch import nn
from torchvision import models

class PCP(nn.Module):
    def __init__(self, num_concepts=8, hidden_dim=512, beta=1., pretrained=True):
        super().__init__()
        self.beta = beta
        self.backbone = models.resnet101(weights=models.ResNet101_Weights.DEFAULT if pretrained else None)
        d = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.projection = nn.Sequential(nn.Linear(d, hidden_dim, bias=False), nn.Linear(hidden_dim, num_concepts, bias=False))
        self.head = nn.Linear(num_concepts, num_concepts, bias=False)

    def forward(self, x, prior=None, sample=True):
        z = self.projection(self.backbone(x))
        if prior is not None:
            if prior.ndim == 1:
                prior = prior.expand_as(z)
            if prior.shape != z.shape:
                raise ValueError('prior must have shape [B,M] or [M]')
            prior = prior.to(z)
            surrogate = torch.bernoulli(prior) if sample else prior
            attention = torch.softmax(z * surrogate, dim=-1)
            refined = z * (1 + self.beta * attention)
        else:
            attention = None
            refined = z
        logits = self.head(refined)
        return {'z': z, 'refined': refined, 'attention': attention, 'logits': logits, 'probabilities': logits.sigmoid()}
