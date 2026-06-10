import torch
import torch.nn as nn
from torch.nn import functional as F



with open("input.txt", "r", encoding="utf-8") as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)

stoi = {ch: i for i, ch in enumerate(vocab_size)}
itos = {i: ch for i, ch in enumerate(vocab_size)}

encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

data = torch.tensor(encode(text), dtype=torch.long)
n = 0.9 * len(data)
train_data = data[:n]
val_data = data[n:]

