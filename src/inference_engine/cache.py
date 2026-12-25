import torch


class KVCache:
    def __init__(self, num_layers: int):
        self.keys = [None] * num_layers
        self.values = [None] * num_layers

    def update(self, layer: int, k, v):
        if self.keys[layer] is None:
            self.keys[layer] = k
        else:
            self.keys[layer] = torch.cat([self.keys[layer], k], dim=2)
        if self.values[layer] is None:
            self.values[layer] = v
        else:
            self.values[layer] = torch.cat([self.values[layer], v], dim=2)

        return self.keys[layer], self.values[layer]

    def length(self) -> int:
        return 0 if self.keys[0] is None else self.keys[0].shape[2]
