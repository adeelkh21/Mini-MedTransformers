import torch
import torch.nn as nn
from backend.utils.core_transformer import (
    TokenEmbedding, PositionalEncoding, TransformerEncoderLayer, MAX_SEQ_LEN
)

class MiniBERTMedQ(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, ffn_dim, num_classes, dropout=0.2):
        super().__init__()
        self.embedding = TokenEmbedding(vocab_size, d_model)
        self.pos_enc = PositionalEncoding(d_model, MAX_SEQ_LEN)
        self.encoder1 = TransformerEncoderLayer(d_model, num_heads, ffn_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.encoder2 = TransformerEncoderLayer(d_model, num_heads, ffn_dim)
        self.dropout2 = nn.Dropout(dropout)
        self.cls_dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, num_classes)
    
    def forward(self, x, padding_mask=None):
        x = self.embedding(x)
        x = self.pos_enc(x)
        x = self.encoder1(x, padding_mask)
        x = self.dropout1(x)
        x = self.encoder2(x, padding_mask)
        x = self.dropout2(x)
        cls_emb = x[:, 0, :]
        cls_emb = self.cls_dropout(cls_emb)
        logits = self.classifier(cls_emb)
        return logits
