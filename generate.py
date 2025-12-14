import torch
from train_cussnet import CussNet, CharTokenizer, BLOCK_SIZE

device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = CharTokenizer.load("tokenizer.json")
model = CussNet(tokenizer.vocab_size).to(device)
model.load_state_dict(torch.load("cussnet.pt", map_location=device))
model.eval()

def generate(prompt, max_new_tokens=300, temperature=0.9, top_k=40):
    idx = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long).to(device)
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -BLOCK_SIZE:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :]

        logits = logits / temperature
        probs = torch.softmax(logits, dim=-1)

        if top_k is not None:
            v, _ = torch.topk(probs, top_k)
            probs[probs < v[:, [-1]]] = 0
            probs = probs / probs.sum()

        next_id = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, next_id], dim=1)

    return tokenizer.decode(idx[0].tolist())

print(generate("yo bro,"))
