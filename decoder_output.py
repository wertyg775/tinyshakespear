import torch
import torch.nn as nn
from torch.nn import functional as F

# 1. HYPERPARAMETERS (Must match your training setup)
block_size = 256
n_embd = 384
num_heads = 6
head_size = n_embd // num_heads
n_layer = 6
dropout = 0.2
device = "mps" if torch.backends.mps.is_available() else "cpu"

# 2. VOCABULARY & MAPPING (Must match your original 'input.txt' vocabulary)
# Note: If your original dataset had a different vocab, make sure this matches exactly.
with open("input.txt", "r", encoding="utf-8") as f:
    text = f.read()
chars = sorted(list(set(text)))
vocab_size = len(chars)

stoi = {ch:i for i, ch in enumerate(chars)}
itos = {i:ch for i, ch in enumerate(chars)}
decode = lambda l: ''.join([itos[i] for i in l])


# 3. RE-DEFINE THE MODEL ARCHITECTURE
class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B,T,C = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2, -1) * (head_size ** -0.5)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)
        out = wei @ v
        return out
    
class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.proj(out)
        out = self.dropout(out)
        return out

class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, n_embd * 4),
            nn.ReLU(),
            nn.Linear(n_embd * 4, n_embd),
            nn.Dropout(dropout)
        )
    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self, n_embd, num_heads):
        super().__init__()
        head_size = n_embd // num_heads
        self.sa = MultiHeadAttention(num_heads, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x
    
class BigramModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, num_heads=num_heads) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lmhead = nn.Linear(n_embd, vocab_size)
    
    def forward(self, idx, targets=None):
        B, T = idx.shape
        token_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))
        x = token_emb + pos_emb
        x = self.blocks(x)
        logits = self.lmhead(x)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)
        
        return logits, loss
    
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, loss = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)

            yield idx_next[0,0].item()


# 4. INITIALIZE AND LOAD THE SAVED WEIGHTS
model = BigramModel()
model.load_state_dict(torch.load("karpathy_gpt.pt", map_location=device))
model.to(device)

# Crucial: Set model to evaluation mode (turns off dropout)
model.eval() 


# 5. GENERATE 10,000 TOKENS
print("Generating 10,000 characters...")
context = torch.zeros((1, 1), dtype=torch.long, device=device) # starting context: newline character (0)

# Generate 10,000 tokens
print(decode(context[0].tolist()), end='', flush=True)
output_file = "out.txt"
with open(output_file, "w", encoding="utf-8") as out_f:
    
    # Write and print the initial context token (usually a newline index 0)
    initial_char = decode(context[0].tolist())
    print(initial_char, end='', flush=True)
    out_f.write(initial_char)
    
    # Loop over the generator stream token by token
    for next_token_id in model.generate(context, max_new_tokens=10000):
        # Decode the single token ID into its character string
        char_output = decode([next_token_id])
        
        # 1. Print to terminal immediately
        print(char_output, end='', flush=True)
        
        # 2. Write to the text file immediately
        out_f.write(char_output)
        
print("\n")
print(f"Generation finished! Text saved to '{output_file}'")