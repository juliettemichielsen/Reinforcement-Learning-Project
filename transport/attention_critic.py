import torch
from torch import nn
# Define a centralized critic that uses attention across robots.
class AttentionCritic(nn.Module):

