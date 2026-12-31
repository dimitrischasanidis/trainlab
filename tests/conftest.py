import torch

# The models here are tiny; extra threads only add contention.
torch.set_num_threads(1)
