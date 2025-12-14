import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import json

# ===============================
# CONFIG
# ===============================
DATA_FILE = "/home/konal.106904/cussnet/tweets.txt"       # <-- put your .txt here
MODEL_OUT = "cussnet.pt"
TOKENIZER_OUT = "tokenizer.json"
BLOCK_SIZE = 256
BATCH_SIZE = 64
EPOCHS = 5
LR = 3e-4
N_LAYER = 6
N_HEAD = 6
N_EMBD = 384
DROPOUT = 0.1


# ===============================
# TOKENIZER (CHAR-LEVEL)
# ===============================
class CharTokenizer:
    def __init__(self, text):
        chars = sorted(list(set(text)))
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}
        self.vocab_size = len(chars)

    def encode(self, s):
        return [self.stoi[c] for c in s]

    def decode(self, ids):
        return ''.join(self.itos[i] for i in ids)

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"stoi": self.stoi}, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            stoi = json.load(f)["stoi"]
        obj = cls.__new__(cls)
        obj.stoi = stoi
        obj.itos = {i: ch for ch, i in stoi.items()}
        obj.vocab_size = len(obj.stoi)
        return obj


# ===============================
# DATASET
# ===============================
class CharDataset(Dataset):
    def __init__(self, data, block_size):
        self.data = data
        self.block_size = block_size

    def __len__(self):
        return len(self.data) - self.block_size

    def __getitem__(self, idx):
        chunk = self.data[idx:idx+self.block_size+1]
        x = chunk[:-1]
        y = chunk[1:]
        return x, y


# ===============================
# MODEL COMPONENTS
# ===============================
class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.head_dim = n_embd // n_head

        self.qkv = nn.Linear(n_embd, 3 * n_embd)
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

        mask = torch.tril(torch.ones(block_size, block_size)).view(1,1,block_size,block_size)
        self.register_buffer("mask", mask)

    def forward(self, x):
        B, T, C = x.size()
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(B,T,self.n_head,self.head_dim).transpose(1,2)
        k = k.view(B,T,self.n_head,self.head_dim).transpose(1,2)
        v = v.view(B,T,self.n_head,self.head_dim).transpose(1,2)

        att = (q @ k.transpose(-2,-1)) / (self.head_dim ** 0.5)
        att = att.masked_fill(self.mask[:,:,:T,:T]==0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.dropout(att)

        out = att @ v
        out = out.transpose(1,2).contiguous().view(B,T,C)
        out = self.proj(out)
        return out


class FeedForward(nn.Module):
    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4*n_embd),
            nn.GELU(),
            nn.Linear(4*n_embd, n_embd),
            nn.Dropout(dropout),
        )
    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size, dropout)
        self.ff = FeedForward(n_embd, dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


class CussNet(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, N_EMBD)
        self.pos_emb = nn.Embedding(BLOCK_SIZE, N_EMBD)
        self.drop = nn.Dropout(DROPOUT)

        self.blocks = nn.ModuleList([
            Block(N_EMBD, N_HEAD, BLOCK_SIZE, DROPOUT)
            for _ in range(N_LAYER)
        ])
        self.ln_f = nn.LayerNorm(N_EMBD)
        self.head = nn.Linear(N_EMBD, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.size()
        pos = torch.arange(0,T,device=idx.device).unsqueeze(0)

        tok = self.token_emb(idx)
        pos = self.pos_emb(pos)
        x = self.drop(tok + pos)

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                                   targets.view(-1))
        return logits, loss


# ===============================
# TRAINING SCRIPT
# ===============================
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    # Load dataset text
    text = Path(DATA_FILE).read_text(encoding="utf-8")

    # Tokenize
    tokenizer = CharTokenizer(text)
    tokenizer.save(TOKENIZER_OUT)

    encoded = tokenizer.encode(text)
    data = torch.tensor(encoded, dtype=torch.long)
    split = int(0.9 * len(data))
    train_data = data[:split]
    val_data = data[split:]

    train_ds = CharDataset(train_data, BLOCK_SIZE)
    val_ds = CharDataset(val_data, BLOCK_SIZE)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)

    model = CussNet(tokenizer.vocab_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    # Training
    for epoch in range(EPOCHS):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            _, loss = model(x, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                _, loss = model(x, y)
                val_loss += loss.item()
        val_loss /= len(val_loader)

        print(f"Epoch {epoch+1}/{EPOCHS} – Val Loss: {val_loss:.4f}")

    torch.save(model.state_dict(), MODEL_OUT)
    print("\n✅ Training complete!")
    print(f"✅ Model saved to: {MODEL_OUT}")
    print(f"✅ Tokenizer saved to: {TOKENIZER_OUT}")


if __name__ == "__main__":
    main()
