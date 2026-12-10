import torch
import torchvision
from torchvision import transforms as T
import medmnist

def class_index(target):
        """Convert a scalar or one-element dataset label into a Python class index.

        Args:
            target: Scalar label or one-element array/tensor, as supplied by
                TissueMNIST. Multi-label targets are not supported.

        Returns:
            int: Class index. DataLoader batches these scalars into an int64 tensor
            of shape ``(B,)``, matching CIFAR labels and the NLL loss interface.
        """
        return int(torch.as_tensor(target).item())


def fetchDataset(name, trainval_split=0.6, test=False, image_size=None):
    """Download/load a classification dataset and apply training/evaluation transforms.

    Args:
        name (str): Exactly ``CIFAR10``, ``CIFAR100``, or ``TissueMNIST``.
        trainval_split (float): Fraction of the official CIFAR training split
            retained for training; use a value strictly between 0 and 1 for
            nonempty partitions. Defaults to 0.6; the training CLI passes 0.8.
            Ignored for TissueMNIST and when test=True.
        test (bool): Return the official test split instead of train/validation
            datasets. Defaults to False.
        image_size (int, optional): Output height and width. Defaults to 32
            for CIFAR and 128 for TissueMNIST. TissueMNIST always loads the
            native 128-pixel archive before any requested resize.

    Returns:
        tuple: ``(train, valid, channels, numclasses)`` when test=False, or
        ``(test, channels, numclasses)`` otherwise. Datasets yield image tensors
        of shape ``(channels, image_size, image_size)`` and scalar class labels.

    Raises:
        ValueError: If name is unsupported.

    Notes:
        Missing files download to ./data for CIFAR and MedMNIST's default root
        (normally ~/.medmnist) for TissueMNIST. CIFAR partition indices use seed
        28215; training alone applies random flips, while evaluation transforms
        are deterministic. TissueMNIST uses its official validation split and
        normalizes grayscale intensities with mean/std 0.5.
    """
    if image_size is None:
        image_size = 128 if name == "TissueMNIST" else 32
    
    transform_cifar = T.Compose([
        T.Resize((image_size, image_size)),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
    ])

    transform_cifar_eval = T.Compose([
            T.Resize((image_size, image_size)),
            T.ToTensor(),
        ])

    transform_tissuemnist = T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.5], std=[0.5]),
    ])

    if name == "CIFAR10":
        numclasses = 10
        channels = 3
        if test:
            test = torchvision.datasets.CIFAR10(root='./data', 
                                                train=False, 
                                                download=True, transform=transform_cifar_eval)
            return test, channels, numclasses
        train = torchvision.datasets.CIFAR10(root='./data',
                                             train=True,
                                             download=True, transform=transform_cifar)
        

    elif name == "CIFAR100":
        numclasses = 100
        channels = 3
        if test:
            test = torchvision.datasets.CIFAR100(root='./data', 
                                                train=False, 
                                                download=True, transform=transform_cifar_eval)
            return test, channels, numclasses
        train = torchvision.datasets.CIFAR100(root='./data',
                                              train=True,
                                              download=True, transform=transform_cifar)

    elif name == "TissueMNIST":
        numclasses=8
        channels=1
        if test:
            test = medmnist.TissueMNIST(split="test",
                                     download=True,
                                     size=128, 
                                     transform=transform_tissuemnist,
                                     target_transform=class_index,)
            return test, channels, numclasses
        train = medmnist.TissueMNIST(split="train",
                                     download=True,
                                     size=128,
                                     transform=transform_tissuemnist,
                                     target_transform=class_index,)
        valid = medmnist.TissueMNIST(split="val",
                                     download=True,
                                     size=128,
                                     transform=transform_tissuemnist,
                                     target_transform=class_index,)
    else:
        raise ValueError(f"The dataset {name} cannot be fetched.")

    if name in ["CIFAR10", "CIFAR100"]:
        n_train = int(trainval_split * len(train))
        n_valid = len(train) - n_train
        
        train, valid = torch.utils.data.random_split(
            train,
            [n_train, n_valid],
            generator=torch.Generator().manual_seed(28215)
        )
        dataset_class = {
            "CIFAR10": torchvision.datasets.CIFAR10,
            "CIFAR100": torchvision.datasets.CIFAR100,
        }[name]

        valid_base = dataset_class(
            root="./data",
            train=True,
            download=True,
            transform=transform_cifar_eval,
        )

        valid = torch.utils.data.Subset(valid_base, valid.indices)
    return train, valid, channels, numclasses
