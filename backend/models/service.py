import torch
import os
import sys
from pathlib import Path
from typing import Dict, Optional
import time

# Add project root to path for any stray imports (just in case)
sys.path.append(str(Path(__file__).parent.parent.parent))

from backend.utils.tokenizer import Tokenizer
from backend.utils.core_transformer import generate_padding_mask
from backend.model_defs.medq import MiniBERTMedQ
from backend.model_defs.medlm.gpt_model import MiniGPT_MedLM
from backend.model_defs.medsum.minit5_model import MiniT5_MedSum

ARTIFACTS_DIR = Path(__file__).parent.parent.parent / "artifacts"
MEDQ_PATH = ARTIFACTS_DIR / "medQ_models" / "miniBERT_medQ_best.pt"
MEDLM_PATH = ARTIFACTS_DIR / "medLM_models" / "miniGPT_medLM.pt"
MEDSUM_PATH = ARTIFACTS_DIR / "medSum_models" / "minit5_medSum.pt"
TOKENIZER_PATH = ARTIFACTS_DIR / "tokenizer.json"

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class ModelManager:
    _instance = None
    
    def __init__(self):
        self.tokenizer: Optional[Tokenizer] = None
        self.medq_model: Optional[MiniBERTMedQ] = None
        self.medlm_model: Optional[MiniGPT_MedLM] = None
        self.medsum_model: Optional[MiniT5_MedSum] = None
        self.medq_labels = ["cause", "definition", "diagnosis", "general", "genetics", "risk", "symptom", "treatment"]
        print(f"ModelManager initialized on {DEVICE}")

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def load_tokenizer(self):
        if self.tokenizer is None:
            if not TOKENIZER_PATH.exists():
                raise FileNotFoundError(f"Tokenizer not found at {TOKENIZER_PATH}")
            self.tokenizer = Tokenizer.load(str(TOKENIZER_PATH))
            print("Tokenizer loaded")
        return self.tokenizer

    def get_medq_model(self):
        if self.medq_model is None:
            print("Loading MedQ model...")
            tokenizer = self.load_tokenizer()
            # Default config: d_model=128, num_heads=4, ffn_dim=256, num_classes=8
            model = MiniBERTMedQ(tokenizer.vocab_size(), 128, 4, 256, 8).to(DEVICE)
            
            if not MEDQ_PATH.exists():
                raise FileNotFoundError(f"MedQ checkpoint not found at {MEDQ_PATH}")
            
            checkpoint = torch.load(MEDQ_PATH, map_location=DEVICE)
            # Handle both full dictionary and state_dict only
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
            
            model.eval()
            self.medq_model = model
            print("MedQ model loaded")
        return self.medq_model

    def get_medlm_model(self):
        if self.medlm_model is None:
            print("Loading MedLM model...")
            tokenizer = self.load_tokenizer()
            # Default config: d_model=128, num_heads=4, ffn_dim=512
            model = MiniGPT_MedLM(tokenizer.vocab_size(), 128, 4, 2, 512).to(DEVICE)
            
            if not MEDLM_PATH.exists():
                # Fallback check - filename might be slightly different
                raise FileNotFoundError(f"MedLM checkpoint not found at {MEDLM_PATH}")
                
            checkpoint = torch.load(MEDLM_PATH, map_location=DEVICE)
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
            
            model.eval()
            self.medlm_model = model
            print("MedLM model loaded")
        return self.medlm_model

    def predict_medq(self, text: str):
        try:
            model = self.get_medq_model()
            tokenizer = self.load_tokenizer()
            
            # Preprocess
            tokens = tokenizer.encode(text, add_cls=True, pad=True)
            x = torch.tensor([tokens], dtype=torch.long).to(DEVICE)
            mask = generate_padding_mask(x).to(DEVICE)
            
            with torch.no_grad():
                logits = model(x, mask)
                probs = torch.softmax(logits, dim=1)
                conf, pred_id = torch.max(probs, dim=1)
                
            category = self.medq_labels[pred_id.item()]
            all_scores = {label: float(probs[0][i].item()) for i, label in enumerate(self.medq_labels)}
            
            return {
                "category": category,
                "confidence": float(conf.item()),
                "all_scores": all_scores
            }
        except Exception as e:
            import traceback
            traceback.print_exc()
            raise e

    def generate_medlm(self, prompt: str, max_tokens: int, temperature: float, top_k: int):
        try:
            model = self.get_medlm_model()
            tokenizer = self.load_tokenizer()
            
            # Preprocess
            input_ids = torch.tensor([tokenizer.encode(prompt, pad=False)], dtype=torch.long).to(DEVICE)
            
            # Generate relies on model.generate method we copied
            # We need to make sure tokens are passed correctly
            output_ids = model.generate(
                input_ids, 
                max_new_tokens=max_tokens, 
                temperature=temperature, 
                top_k=top_k
            )
            
            # Decode only the new tokens
            new_tokens_ids = output_ids[0][input_ids.shape[1]:]  
            generated_text = tokenizer.decode(new_tokens_ids.tolist(), skip_special_tokens=True)
            
            return {
                "generated_text": generated_text,
                "tokens_generated": len(new_tokens_ids)
            }
        except Exception as e:
            import traceback
            traceback.print_exc()
            raise e

    def get_medsum_model(self):
        if self.medsum_model is None:
            try:
                print("Loading MedSum model...")
                tokenizer = self.load_tokenizer()
                # Default config: d_model=256, num_heads=4, d_ff=1024
                # Note: The checkpoint seems to use d_model=256 based on the error "size mismatch... 128 vs 256"
                model = MiniT5_MedSum(tokenizer.vocab_size(), 256, 2, 2, 4, 1024, pad_token_id=tokenizer.pad_id).to(DEVICE)
                
                if not MEDSUM_PATH.exists():
                    raise FileNotFoundError(f"MedSum checkpoint not found at {MEDSUM_PATH}")
                
                checkpoint = torch.load(MEDSUM_PATH, map_location=DEVICE)
                if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                    model.load_state_dict(checkpoint['model_state_dict'])
                else:
                    model.load_state_dict(checkpoint)
                
                model.eval()
                self.medsum_model = model
                print("MedSum model loaded")
            except Exception as e:
                import traceback
                traceback.print_exc()
                raise e
        return self.medsum_model

    def summarize_medsum(self, text: str, max_length: int, method: str):
        try:
            model = self.get_medsum_model()
            tokenizer = self.load_tokenizer()
            
            # Preprocess - T5 encoder input
            input_ids = torch.tensor([tokenizer.encode(text, pad=True, add_eos=True)], dtype=torch.long).to(DEVICE)
            
            # Helper for greedy decode
            model.eval()
            with torch.no_grad():
                # Create encoder mask
                enc_mask = model.mask_generator.create_masks(input_ids, input_ids[:,:1], DEVICE)[0] # minimal decoder input to get masks
                
                encoder_output = model.encode(input_ids, enc_mask)
                
                # Start with <bos> or <pad> (tokenizer bos_id)
                # tokenizer.pad_id is 0.
                decoder_input = torch.tensor([[tokenizer.pad_id]], dtype=torch.long).to(DEVICE)
                
                generated = []
                
                for _ in range(max_length):
                    cross_mask = model.mask_generator.create_masks(input_ids, decoder_input, DEVICE)[2]
                    logits = model.generate_step(encoder_output, decoder_input, cross_mask)
                    
                    # Greedy: take max
                    next_token = logits.argmax(dim=-1)
                    
                    # Append
                    decoder_input = torch.cat([decoder_input, next_token.unsqueeze(1)], dim=1)
                    token_id = next_token.item()
                    
                    if token_id == tokenizer.eos_id:
                        break
                        
                    generated.append(token_id)
            
            summary = tokenizer.decode(generated, skip_special_tokens=True)
            
            return {
                "summary": summary
            }
        except Exception as e:
            import traceback
            traceback.print_exc()
            raise e

model_manager = ModelManager.get_instance()
