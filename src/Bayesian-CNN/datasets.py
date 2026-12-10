import torch
import torchvision
from torchvision import transforms as T
import medmnist

def class_index(target):
        return int(torch.as_tensor(target).item())


def fetchDataset(name, trainval_split=0.6, test=False, image_size=None):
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
