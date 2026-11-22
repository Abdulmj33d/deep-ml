import torch
from torch.utils.data import TensorDataset, DataLoader

def batch_stats(X, y):
    """Wrap X and y in TensorDataset + DataLoader(batch_size=4, shuffle=False).

    Return (num_batches, first_batch_X_shape_tuple).
    """
    tensors_dataset = TensorDataset(X,y)
    loader = DataLoader(tensors_dataset, batch_size = 4, shuffle= False)

    batch_count = 0
    batch_shape = None
    for idx, (batch_data, batch_target) in enumerate(loader):
        if idx == 0:
            batch_shape = tuple(batch_data.shape)
        
        batch_count += 1

    return (batch_count, batch_shape)
