import torch


def main() -> None:
    print(torch.backends.mps.is_available())
