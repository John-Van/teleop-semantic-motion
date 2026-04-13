from __future__ import annotations
import torch
import torch.nn as nn


class HACVAE(nn.Module):
    def __init__(self, theta_dim: int, latent_dim: int, cond_dim: int, hidden_dim: int):
        super().__init__()
        self.hand_emb = nn.Embedding(2, cond_dim // 2)
        self.mm_emb = nn.Embedding(8, cond_dim // 2)
        enc_in = theta_dim + cond_dim
        self.encoder = nn.Sequential(
            nn.Linear(enc_in, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)
        dec_in = latent_dim + cond_dim
        self.decoder = nn.Sequential(
            nn.Linear(dec_in, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, theta_dim),
        )

    def cond(self, handedness, meta_motion):
        return torch.cat([self.hand_emb(handedness), self.mm_emb(meta_motion)], dim=-1)

    def encode(self, theta, handedness, meta_motion):
        c = self.cond(handedness, meta_motion)
        h = self.encoder(torch.cat([theta, c], dim=-1))
        return self.mu(h), self.logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, handedness, meta_motion):
        c = self.cond(handedness, meta_motion)
        return self.decoder(torch.cat([z, c], dim=-1))

    def forward(self, theta, handedness, meta_motion):
        mu, logvar = self.encode(theta, handedness, meta_motion)
        z = self.reparameterize(mu, logvar)
        theta_hat = self.decode(z, handedness, meta_motion)
        return theta_hat, mu, logvar
