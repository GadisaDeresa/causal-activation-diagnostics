import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split


TRAIN_TRANSFORMS = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2023, 0.1994, 0.2010)),
])

TEST_TRANSFORMS = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2023, 0.1994, 0.2010)),
])


def get_cifar10_loaders(root="./data/raw", batch_size=128,
                         num_workers=2, val_split=0.1, seed=42,
                         subset_train=5000, subset_test=1000):
    """
    Returns dict with keys: train, val, test

    Train and val use SEPARATE underlying datasets so transforms
    do not collide. The val set is sliced from the training pool
    but with TEST_TRANSFORMS (no augmentation).
    """
    from torch.utils.data import Subset
    import torch as _t

    # Two independent dataset views with different transforms
    train_full_aug   = datasets.CIFAR10(root, train=True,  download=True,
                                          transform=TRAIN_TRANSFORMS)
    train_full_clean = datasets.CIFAR10(root, train=True,  download=True,
                                          transform=TEST_TRANSFORMS)
    test_full        = datasets.CIFAR10(root, train=False, download=True,
                                          transform=TEST_TRANSFORMS)

    # Reproducible permutation for splits
    gen     = _t.Generator().manual_seed(seed)
    perm    = _t.randperm(len(train_full_aug), generator=gen).tolist()

    # First slice into train pool / val pool
    n_val_full   = int(len(train_full_aug) * val_split)
    val_pool_idx = perm[:n_val_full]
    train_pool_idx = perm[n_val_full:]

    # Then sub-sample for CPU tractability (deterministic)
    train_idx = train_pool_idx[:subset_train]
    val_idx   = val_pool_idx[:max(1, int(subset_train * val_split / (1 - val_split)))]

    # Test subset
    test_perm = _t.randperm(len(test_full), generator=gen).tolist()
    test_idx  = test_perm[:subset_test]

    # Build subsets — each from its own underlying dataset view
    train_ds = Subset(train_full_aug,   train_idx)   # WITH augmentation
    val_ds   = Subset(train_full_clean, val_idx)     # NO augmentation
    test_ds  = Subset(test_full,        test_idx)    # NO augmentation

    loaders = {
        "train": DataLoader(train_ds, batch_size=batch_size,
                            shuffle=True,  num_workers=num_workers,
                            pin_memory=False),
        "val":   DataLoader(val_ds,   batch_size=batch_size,
                            shuffle=False, num_workers=num_workers,
                            pin_memory=False),
        "test":  DataLoader(test_ds,  batch_size=batch_size,
                            shuffle=False, num_workers=num_workers,
                            pin_memory=False),
    }

    print(f"[cifar10] train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")
    print(f"[cifar10] train transform: TRAIN_TRANSFORMS (augmented)")
    print(f"[cifar10] val transform:   TEST_TRANSFORMS  (clean)")
    return loaders