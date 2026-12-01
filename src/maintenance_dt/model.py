import torch
import torch.nn as nn
import torch.nn.functional as F


class Head(nn.Module):
    def __init__(self, n_embd, head_size, block_size, dropout=0.1):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(3 * block_size, 3 * block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, attention_mask=None):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)

        # wei = q @ k.transpose(-2, -1) * (C ** -0.5)
        wei = q @ k.transpose(-2, -1) * (k.size(-1) ** -0.5)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))

        query_mask = None
        if attention_mask is not None:
            key_mask = attention_mask.unsqueeze(1)
            query_mask = attention_mask.unsqueeze(-1)
            wei = wei.masked_fill(key_mask == 0, float('-inf'))
            wei = wei.masked_fill(query_mask == 0, 0.0)

        wei = F.softmax(wei, dim=-1)
        if query_mask is not None:
            wei = wei * query_mask
        wei = self.dropout(wei)
        out = wei @ v
        return out


class MultiHeadAttention(nn.Module):
    def __init__(self, n_embd, num_heads, head_size, block_size, dropout=0.1):
        super().__init__()
        self.heads = nn.ModuleList([Head(n_embd, head_size, block_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, attention_mask=None):
        out = torch.cat([h(x, attention_mask) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out


class FeedForward(nn.Module):
    def __init__(self, n_embd, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout=0.1):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_embd, n_head, head_size, block_size, dropout)
        self.ffwd = FeedForward(n_embd, dropout)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x, attention_mask=None):
        x = x + self.sa(self.ln1(x), attention_mask)
        x = x + self.ffwd(self.ln2(x))
        return x


class DecisionTransformer(nn.Module):
    def __init__(self, state_dim, action_dim, n_embd, n_head, n_block, block_size, dropout=0.1):
        super().__init__()
        self.max_len = block_size
        self.state_dim = state_dim
        self.act_dim = action_dim
        self.hidden_size = n_embd

        self.embed_state = nn.Linear(state_dim, n_embd)
        self.embed_action = nn.Linear(action_dim, n_embd)
        self.embed_return = nn.Linear(1, n_embd)
        self.embed_timestep = nn.Embedding(500, n_embd)
        self.embed_ln = nn.LayerNorm(n_embd)
        self.embed_dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            Block(n_embd, n_head, block_size, dropout) for _ in range(n_block)
        ])
        self.final_ln = nn.LayerNorm(n_embd)

        self.predict_action = nn.Linear(n_embd, action_dim)
        self.predict_state = nn.Linear(n_embd, state_dim)
        self.predict_return = nn.Linear(n_embd, 1)

    def forward(self, states, actions, returns_to_go, timesteps, attention_mask=None):
        B, T, M = states.shape

        if attention_mask is None:
            attention_mask = torch.ones((B, T), dtype=torch.float32, device=states.device)

        state_embeddings = self.embed_state(states.float())
        action_embeddings = self.embed_action(actions.float())
        return_embeddings = self.embed_return(returns_to_go.unsqueeze(-1).float())
        time_embeddings = self.embed_timestep(timesteps)

        state_embeddings += time_embeddings
        action_embeddings += time_embeddings
        return_embeddings += time_embeddings

        stacked_inputs = torch.stack((return_embeddings, state_embeddings, action_embeddings), dim=1)
        stacked_inputs = stacked_inputs.permute(0, 2, 1, 3).reshape(B, 3 * T, -1)
        stacked_inputs = self.embed_ln(stacked_inputs)
        stacked_inputs = self.embed_dropout(stacked_inputs)

        stacked_attention_mask = torch.stack(
            (attention_mask, attention_mask, attention_mask), dim=1
        ).permute(0, 2, 1).reshape(B, 3 * T)

        x = stacked_inputs
        for block in self.blocks:
            x = block(x, stacked_attention_mask)

        x = self.final_ln(x)
        x = x.reshape(B, T, 3, -1).permute(0, 2, 1, 3)

        action_preds = self.predict_action(x[:, 1])
        return action_preds

    def get_action(self, states, actions, returns_to_go, timesteps):
        states = states.reshape(1, -1, self.state_dim)
        actions = actions.reshape(1, -1, self.act_dim)
        returns_to_go = returns_to_go.reshape(1, -1)
        timesteps = timesteps.reshape(1, -1)

        device = states.device
        pad_len = self.max_len - states.shape[1]

        if pad_len > 0:
            states = torch.cat([torch.zeros((1, pad_len, self.state_dim), device=device), states], dim=1)
            actions = torch.cat([torch.zeros((1, pad_len, self.act_dim), device=device), actions], dim=1)
            returns_to_go = torch.cat([torch.zeros((1, pad_len), device=device), returns_to_go], dim=1)
            timesteps = torch.cat([torch.zeros((1, pad_len), device=device, dtype=torch.long), timesteps], dim=1)
            attention_mask = torch.cat([
                torch.zeros((1, pad_len), device=device),
                torch.ones((1, self.max_len - pad_len), device=device)
            ], dim=1)
        else:
            attention_mask = torch.ones((1, self.max_len), device=device)

        action_logits = self.forward(states, actions, returns_to_go, timesteps, attention_mask)
        logits = action_logits[:, -1]
        probs = torch.sigmoid(logits)
        sampled_actions = (probs > 0.5).int()
        return sampled_actions[0]
