import torch


def pad_left(sequences, pad_id):

    max_len = max([len(seq) for seq in sequences])

    bools = []
    nums = []

    for seq in sequences:
        missing = max_len - len(seq)

        nums.append([pad_id] * missing + seq)

        bools.append([False] * missing + [True] * len(seq))

    return torch.tensor(nums), torch.tensor(bools)
