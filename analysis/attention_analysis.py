import torch


# Calculate how much attention is directed toward faulty robots.
def faulty_attention_mass(weights, fault_mask):
