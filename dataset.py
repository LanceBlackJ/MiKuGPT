import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path

class PretrainDataset(Dataset):
    def __init__(self, data_path, block_size=768):
        super().__init__()
        self.data = np.memmap(data_path, dtype=np.uint16, mode="r")
        self.block_size = block_size

    def __len__(self):
        return (len(self.data) - 1) // self.block_size

    def __getitem__(self, index):
        start = index * self.block_size
        end = start + self.block_size
        tokens = torch.from_numpy(self.data[start: end + 1].astype(np.int64))
        x = tokens[:-1]
        y = tokens[1:]
        return x, y

def create_dataloaders(data_dir, batch_size, block_size, num_workers=0, dataset_cls=PretrainDataset):
    data_dir = Path(data_dir)
    train_dataset = dataset_cls(data_dir / "train.bin", block_size)
    val_dataset = dataset_cls(data_dir / "val.bin", block_size)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        generator=torch.Generator()
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    return train_loader, val_loader

class SFTDataset(Dataset):
    def __init__(self, data_path, block_size=768):
        super().__init__()
        self.data = np.memmap(data_path, dtype=np.int16, mode="r").reshape(-1, 2, block_size)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        example = torch.from_numpy(self.data[index].astype(np.int64))
        x = example[0]
        y = example[1]
        return x, y
    
class DPODataset(Dataset):
    def __init__(self, data_path, block_size=768):
        super().__init__()
        self.data = np.memmap(data_path, dtype=np.int16, mode="r").reshape(-1, 2, 2, block_size)
    
    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        example = torch.from_numpy(self.data[index].astype(np.int64))
        chosen_x = example[0, 0]
        chosen_y = example[0, 1]
        rejected_x = example[1, 0]
        rejected_y = example[1, 1]
        return chosen_x, chosen_y, rejected_x, rejected_y
