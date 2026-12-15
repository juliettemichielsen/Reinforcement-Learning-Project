import torch
from torch import nnv
from transport.attention_critic import AttentionCritic


# Replace learned attention weights with equal weights.
class UniformAttentionCritic(AttentionCritic):
