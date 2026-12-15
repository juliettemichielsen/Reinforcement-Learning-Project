import torch
from torch import nn
# Define a centralized critic that uses attention across robots.
class AttentionCritic(nn.Module):
def __init__(self, n_obs, hidden=256, embed=64, heads=4):
        super().__init__()
# Store the embedding dimension for reshaping observations.
        self.embed_dim = embed
