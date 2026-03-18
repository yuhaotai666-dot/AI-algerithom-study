import torch
from torch import nn

class GRUModel(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_size=128, num_layers=2, num_classes=2, dropout=0.2):
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embed_dim,
            padding_idx=0
        )

        self.gru = nn.GRU(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        # 双向 => hidden_size * 2
        self.linear = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, input_ids):
        """
        input_ids: LongTensor [batch_size, seq_len]
        """
        embed = self.embedding(input_ids)              # [B, T, E]
        out, h_n = self.gru(embed)                     # out: [B, T, 2H]  h_n: [2*num_layers, B, H]

        # 取最后一层的正向+反向 hidden 拼起来
        # h_n 的最后两层分别是：最后一层 forward, 最后一层 backward
        forward_last = h_n[-2]                         # [B, H]
        backward_last = h_n[-1]                        # [B, H]
        feat = torch.cat([forward_last, backward_last], dim=1)  # [B, 2H]

        logits = self.linear(feat)                     # [B, num_classes]
        return logits
