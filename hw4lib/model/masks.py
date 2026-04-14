import torch

def PadMask(padded_input, input_lengths):
    N, T = padded_input.shape[0], padded_input.shape[1]
    device = padded_input.device
    positions = torch.arange(T, device=device).unsqueeze(0).expand(N, T)
    mask = positions >= input_lengths.unsqueeze(1)
    return mask

def CausalMask(padded_input):
    T = padded_input.shape[1]
    device = padded_input.device
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=device), diagonal=1)
    return mask
