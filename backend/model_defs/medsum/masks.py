import torch
from typing import Optional

def create_encoder_padding_mask(input_ids: torch.Tensor, pad_token_id: int) -> torch.Tensor:
    padding_mask = (input_ids == pad_token_id)
    padding_mask = padding_mask.unsqueeze(1).unsqueeze(2)
    padding_mask = padding_mask.float().masked_fill(padding_mask, float('-inf'))
    return padding_mask

def create_decoder_causal_mask(tgt_len: int, device: torch.device = None) -> torch.Tensor:
    mask = torch.triu(torch.ones(tgt_len, tgt_len, device=device), diagonal=1)
    mask = mask.masked_fill(mask == 1, float('-inf'))
    return mask

def create_decoder_padding_mask(target_ids: torch.Tensor, pad_token_id: int) -> torch.Tensor:
    padding_mask = (target_ids == pad_token_id)
    padding_mask = padding_mask.unsqueeze(1).unsqueeze(2)
    padding_mask = padding_mask.float().masked_fill(padding_mask, float('-inf'))
    return padding_mask

def create_cross_attention_mask(encoder_input_ids: torch.Tensor, pad_token_id: int) -> torch.Tensor:
    padding_mask = (encoder_input_ids == pad_token_id)
    padding_mask = padding_mask.unsqueeze(1).unsqueeze(2)
    padding_mask = padding_mask.float().masked_fill(padding_mask, float('-inf'))
    return padding_mask

def combine_decoder_masks(causal_mask: torch.Tensor, padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    if padding_mask is None:
        return causal_mask
    causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)
    combined = causal_mask + padding_mask
    return combined

class MaskGenerator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id
    
    def create_masks(self, encoder_input_ids: torch.Tensor, decoder_input_ids: torch.Tensor, device: torch.device = None) -> tuple:
        encoder_mask = create_encoder_padding_mask(encoder_input_ids, self.pad_token_id)
        tgt_len = decoder_input_ids.size(1)
        causal_mask = create_decoder_causal_mask(tgt_len, device)
        decoder_padding_mask = create_decoder_padding_mask(decoder_input_ids, self.pad_token_id)
        decoder_mask = combine_decoder_masks(causal_mask, decoder_padding_mask)
        cross_attention_mask = create_cross_attention_mask(encoder_input_ids, self.pad_token_id)
        return encoder_mask, decoder_mask, cross_attention_mask
    
    def create_inference_masks(self, encoder_input_ids: torch.Tensor, decoder_len: int, device: torch.device = None) -> tuple:
        encoder_mask = create_encoder_padding_mask(encoder_input_ids, self.pad_token_id)
        decoder_mask = create_decoder_causal_mask(decoder_len, device)
        cross_attention_mask = create_cross_attention_mask(encoder_input_ids, self.pad_token_id)
        return encoder_mask, decoder_mask, cross_attention_mask
