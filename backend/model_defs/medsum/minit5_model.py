import torch
import torch.nn as nn
import math
from typing import Optional
from .encoder_block import Encoder
from .decoder_block import Decoder
from .masks import MaskGenerator, create_decoder_causal_mask

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)

class MiniT5_MedSum(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        num_encoder_layers: int = 2,
        num_decoder_layers: int = 2,
        num_heads: int = 4,
        d_ff: int = 1024,
        max_encoder_len: int = 128,
        max_decoder_len: int = 64,
        dropout: float = 0.1,
        pad_token_id: int = 0
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.pad_token_id = pad_token_id
        self.max_encoder_len = max_encoder_len
        self.max_decoder_len = max_decoder_len
        
        self.shared_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)
        self.pos_encoder = PositionalEncoding(d_model, max_encoder_len, dropout)
        self.pos_decoder = PositionalEncoding(d_model, max_decoder_len, dropout)
        
        self.encoder = Encoder(num_encoder_layers, d_model, num_heads, d_ff, dropout)
        self.decoder = Decoder(num_decoder_layers, d_model, num_heads, d_ff, dropout)
        self.output_projection = nn.Linear(d_model, vocab_size)
        self.mask_generator = MaskGenerator(pad_token_id)
        
        self._init_weights()
    
    def _init_weights(self):
        for name, param in self.named_parameters():
            if 'weight' in name and param.dim() > 1:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
        nn.init.normal_(self.shared_embedding.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.shared_embedding.weight[self.pad_token_id].zero_()

    def encode(self, encoder_input_ids: torch.Tensor, encoder_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.shared_embedding(encoder_input_ids) * math.sqrt(self.d_model)
        x = self.pos_encoder(x)
        encoder_output = self.encoder(x, mask=encoder_mask)
        return encoder_output

    def decode(self, decoder_input_ids: torch.Tensor, encoder_output: torch.Tensor, decoder_mask: Optional[torch.Tensor] = None, cross_attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.shared_embedding(decoder_input_ids) * math.sqrt(self.d_model)
        x = self.pos_decoder(x)
        decoder_output = self.decoder(x, encoder_output, self_attn_mask=decoder_mask, cross_attn_mask=cross_attention_mask)
        return decoder_output

    def forward(self, encoder_input_ids: torch.Tensor, decoder_input_ids: torch.Tensor, encoder_mask: Optional[torch.Tensor] = None, decoder_mask: Optional[torch.Tensor] = None, cross_attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        device = encoder_input_ids.device
        if encoder_mask is None or decoder_mask is None or cross_attention_mask is None:
            enc_mask, dec_mask, cross_mask = self.mask_generator.create_masks(encoder_input_ids, decoder_input_ids, device)
            encoder_mask = encoder_mask if encoder_mask is not None else enc_mask
            decoder_mask = decoder_mask if decoder_mask is not None else dec_mask
            cross_attention_mask = cross_attention_mask if cross_attention_mask is not None else cross_mask
        
        encoder_output = self.encode(encoder_input_ids, encoder_mask)
        decoder_output = self.decode(decoder_input_ids, encoder_output, decoder_mask, cross_attention_mask)
        logits = self.output_projection(decoder_output)
        return logits

    def generate_step(self, encoder_output: torch.Tensor, decoder_input_ids: torch.Tensor, cross_attention_mask: torch.Tensor) -> torch.Tensor:
        tgt_len = decoder_input_ids.size(1)
        device = decoder_input_ids.device
        decoder_mask = create_decoder_causal_mask(tgt_len, device)
        decoder_output = self.decode(decoder_input_ids, encoder_output, decoder_mask, cross_attention_mask)
        last_hidden = decoder_output[:, -1, :]
        logits = self.output_projection(last_hidden)
        return logits
