import torch
from torch import nn
from transport.attention_critic import AttentionCritic
 # Count the number of parameters updated during training.
def count_parameters(model):
