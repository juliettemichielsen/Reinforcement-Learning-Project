import torch


# Calculate how much attention is directed toward faulty robots.
def faulty_attention_mass(weights, fault_mask):
 # Convert the fault indicators to the same device as the weights.
    fault_mask = torch.as_tensor(
        fault_mask,
        device=weights.device,
        dtype=weights.dtype
    )
  # Verify that the mask contains one indicator per key robot.
    if fault_mask.shape != (weights.shape[-1],):
        raise ValueError("Fault mask has incorrect dimensions.")
 # Sum the attention assigned to faulty key robots.
    mass = (weights * fault_mask).sum(dim=-1)
 # Average across attention heads and query robots.
    return mass.mean(dim=(-2, -1))
# Measure the concentration of the attention distribution.
def attention_entropy(weights, eps=1e-12):
 
    # Prevent numerical errors when attention weights are zero.
    safe_weights = weights.clamp_min(eps)
  # Calculate entropy across the key robots.
    entropy = -(
        weights * safe_weights.log()
    ).sum(dim=-1)
 # Normalize by the maximum possible entropy.
    maximum = weights.new_tensor(
        float(weights.shape[-1])
    ).log()

    return entropy / maximum.clamp_min(eps)
