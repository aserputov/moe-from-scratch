import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import time
import tiktoken


# ============================================================
# Standard GPT-2 Components
# ============================================================

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.c_attn = nn.Linear(d_model, 3 * d_model)
        self.c_proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, T, C = x.size()
        qkv = self.c_attn(x)
        q, k, v = qkv.split(C, dim=2)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = torch.tril(torch.ones(T, T, device=x.device)).unsqueeze(0).unsqueeze(0)
        scores = scores.masked_fill(mask == 0, float('-inf'))
        weights = torch.softmax(scores, dim=-1)
        out = torch.matmul(weights, v)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(out)


class FeedForward(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.c_fc = nn.Linear(d_model, 4 * d_model)
        self.c_proj = nn.Linear(4 * d_model, d_model)

    def forward(self, x):
        x = self.c_fc(x)
        x = x * torch.sigmoid(1.702 * x)
        return self.c_proj(x)


# ============================================================
# Mixture of Experts
# ============================================================

class MoELayer(nn.Module):
    def __init__(self, d_model, num_experts=8, top_k=2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = nn.Linear(d_model, num_experts, bias=False)
        self.experts = nn.ModuleList([FeedForward(d_model) for _ in range(num_experts)])

    def forward(self, x):
        B, T, C = x.size()
        x_flat = x.view(-1, C)
        n_tokens = x_flat.size(0)

        router_logits = self.router(x_flat)
        router_probs = F.softmax(router_logits, dim=-1)

        top_k_probs, top_k_indices = torch.topk(router_probs, self.top_k, dim=-1)
        top_k_probs = top_k_probs / top_k_probs.sum(dim=-1, keepdim=True)

        output = torch.zeros_like(x_flat)

        for i in range(self.num_experts):
            mask = (top_k_indices == i).any(dim=-1)
            if not mask.any():
                continue

            expert_input = x_flat[mask]
            expert_output = self.experts[i](expert_input)

            weight_mask = (top_k_indices[mask] == i).float()
            weights = (top_k_probs[mask] * weight_mask).sum(dim=-1, keepdim=True)

            output[mask] += weights * expert_output

        # load balancing loss
        fraction = torch.zeros(self.num_experts, device=x.device)
        for i in range(self.num_experts):
            fraction[i] = (top_k_indices == i).float().sum() / (n_tokens * self.top_k)
        avg_prob = router_probs.mean(dim=0)
        self.balance_loss = self.num_experts * (fraction * avg_prob).sum()

        return output.view(B, T, C)


# ============================================================
# MoE Transformer
# ============================================================

class MoETransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, num_experts=8, top_k=2):
        super().__init__()
        self.ln_1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.ln_2 = nn.LayerNorm(d_model)
        self.moe = MoELayer(d_model, num_experts=num_experts, top_k=top_k)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.moe(self.ln_2(x))
        return x


class MoEGPT2(nn.Module):
    def __init__(self, vocab_size=50257, d_model=768, n_heads=12, n_layers=12,
                 max_len=1024, num_experts=8, top_k=2):
        super().__init__()
        self.d_model = d_model
        self.wte = nn.Embedding(vocab_size, d_model)
        self.wpe = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([
            MoETransformerBlock(d_model, n_heads, num_experts, top_k)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)

    def forward(self, input_ids):
        B, T = input_ids.size()
        positions = torch.arange(T, device=input_ids.device).unsqueeze(0)
        x = self.wte(input_ids) + self.wpe(positions)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return x @ self.wte.weight.T

    def get_balance_loss(self):
        total = 0
        for block in self.blocks:
            total += block.moe.balance_loss
        return total / len(self.blocks)

    def get_router_stats(self):
        stats = []
        for i, block in enumerate(self.blocks):
            moe = block.moe
            stats.append({
                "layer": i,
                "balance_loss": moe.balance_loss.item(),
            })
        return stats


# ============================================================
# Dense GPT-2 (same size for comparison)
# ============================================================

class DenseTransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.ln_1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.ln_2 = nn.LayerNorm(d_model)
        self.mlp = FeedForward(d_model)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class DenseGPT2(nn.Module):
    def __init__(self, vocab_size=50257, d_model=768, n_heads=12, n_layers=12, max_len=1024):
        super().__init__()
        self.d_model = d_model
        self.wte = nn.Embedding(vocab_size, d_model)
        self.wpe = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([
            DenseTransformerBlock(d_model, n_heads) for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)

    def forward(self, input_ids):
        B, T = input_ids.size()
        positions = torch.arange(T, device=input_ids.device).unsqueeze(0)
        x = self.wte(input_ids) + self.wpe(positions)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return x @ self.wte.weight.T


# ============================================================
# Training
# ============================================================

def train_model(model, train_tokens, epochs=3, lr=1e-3, seq_len=64,
                balance_coeff=0.01, is_moe=False):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    n_seqs = max(1, (len(train_tokens) - 1) // seq_len)

    for epoch in range(epochs):
        total_loss = 0
        total_balance = 0
        n_batches = 0

        for i in range(n_seqs):
            start = i * seq_len
            end = min(start + seq_len + 1, len(train_tokens))
            if end - start < 2:
                continue

            chunk = train_tokens[start:end]
            input_ids = torch.tensor([chunk[:-1]])
            targets = torch.tensor([chunk[1:]])

            logits = model(input_ids)
            lm_loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
            )

            if is_moe:
                b_loss = model.get_balance_loss()
                loss = lm_loss + balance_coeff * b_loss
                total_balance += b_loss.item()
            else:
                loss = lm_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += lm_loss.item()
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        if is_moe:
            avg_bal = total_balance / max(n_batches, 1)
            print(f"  Epoch {epoch+1}/{epochs}  lm_loss: {avg_loss:.4f}  balance_loss: {avg_bal:.4f}")
        else:
            print(f"  Epoch {epoch+1}/{epochs}  loss: {avg_loss:.4f}")


def generate(model, tokens, max_tokens=50):
    model.eval()
    tokens = list(tokens)
    with torch.no_grad():
        for _ in range(max_tokens):
            input_ids = torch.tensor([tokens[-512:]])
            logits = model(input_ids)
            next_token = torch.argmax(logits[0, -1, :]).item()
            tokens.append(next_token)
    return tokens


# ============================================================
# Benchmark: MoE vs Dense
# ============================================================

def benchmark():
    enc = tiktoken.get_encoding("gpt2")

    train_text = (
        "The transformer architecture has revolutionized natural language processing. "
        "Self-attention allows every token to attend to every other token in the sequence. "
        "The key innovation is the scaled dot-product attention mechanism. "
        "Multi-head attention runs multiple attention operations in parallel. "
        "Feed-forward networks process each position independently after attention. "
        "Layer normalization stabilizes training by normalizing activations. "
        "Residual connections help gradients flow through deep networks. "
        "Positional encodings add sequence order information to the model. "
        "The encoder processes the input sequence bidirectionally. "
        "The decoder generates output tokens one at a time autoregressively. "
        "Mixture of experts replaces the dense feed-forward layer with multiple experts. "
        "A router network selects which experts process each token. "
        "Only a subset of experts are activated for each token, saving compute. "
        "Load balancing ensures all experts get used roughly equally. "
    ) * 20
    train_tokens = enc.encode(train_text)

    d_model = 256
    n_heads = 4
    n_layers = 4
    num_experts = 8
    top_k = 2

    print("=" * 60)
    print("Mixture of Experts: MoE vs Dense Transformer")
    print("=" * 60)

    # --- Dense model ---
    dense = DenseGPT2(d_model=d_model, n_heads=n_heads, n_layers=n_layers)
    dense_params = sum(p.numel() for p in dense.parameters())

    print(f"\n  Dense model: {dense_params:,} params")
    print(f"  Architecture: {n_layers} layers, d={d_model}, {n_heads} heads")
    print(f"  Training on {len(train_tokens)} tokens\n")

    start = time.time()
    train_model(dense, train_tokens, epochs=5, lr=3e-4, seq_len=64)
    dense_time = time.time() - start

    prompt = enc.encode("The transformer")
    dense_out = generate(dense, prompt, max_tokens=30)
    print(f"  Output: {enc.decode(dense_out)[:100]}")
    print(f"  Time: {dense_time:.1f}s")

    # --- MoE model ---
    moe = MoEGPT2(d_model=d_model, n_heads=n_heads, n_layers=n_layers,
                   num_experts=num_experts, top_k=top_k)
    moe_total = sum(p.numel() for p in moe.parameters())

    ffn_per_block = sum(p.numel() for p in moe.blocks[0].moe.experts[0].parameters())
    active_params = moe_total - n_layers * ffn_per_block * (num_experts - top_k)

    print(f"\n  MoE model: {moe_total:,} total params, ~{active_params:,} active per token")
    print(f"  Architecture: {n_layers} layers, d={d_model}, {n_heads} heads")
    print(f"  Experts: {num_experts} per layer, top-{top_k} routing\n")

    start = time.time()
    train_model(moe, train_tokens, epochs=5, lr=3e-4, seq_len=64, balance_coeff=0.01, is_moe=True)
    moe_time = time.time() - start

    moe_out = generate(moe, prompt, max_tokens=30)
    print(f"  Output: {enc.decode(moe_out)[:100]}")
    print(f"  Time: {moe_time:.1f}s")

    # --- Router analysis ---
    print(f"\n  Router analysis:")
    model_input = torch.tensor([train_tokens[:64]])
    moe.eval()
    with torch.no_grad():
        _ = moe(model_input)
        for block_idx, block in enumerate(moe.blocks):
            router_logits = block.moe.router(
                moe.ln_f(moe.wte(model_input) + moe.wpe(
                    torch.arange(64).unsqueeze(0)
                )).view(-1, d_model) if block_idx == 0 else
                block.ln_2(torch.zeros(1, 64, d_model)).view(-1, d_model)
            )
            probs = F.softmax(router_logits, dim=-1)
            usage = probs.mean(dim=0)
            print(f"    Layer {block_idx}: expert usage = [{', '.join(f'{u:.2f}' for u in usage)}]")

    # --- Comparison ---
    print(f"\n  Summary:")
    print(f"    Dense:  {dense_params:,} params, {dense_time:.1f}s training")
    print(f"    MoE:    {moe_total:,} total params, ~{active_params:,} active, {moe_time:.1f}s training")
    print(f"    MoE has {moe_total/dense_params:.1f}x params but ~{active_params/dense_params:.1f}x active compute")
    print("=" * 60)


if __name__ == "__main__":
    benchmark()
