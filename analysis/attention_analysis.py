import torch


# Calculate how much attention is directed toward faulty robots.
def faulty_attention_mass(weights, fault_mask):
 # Convert the fault indicators to the same device as the weights.
    fault_mask = torch.as_tensor(
        fault_mask,
        device=weights.device,
        dtype=weights.dtype
    )
