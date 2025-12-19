"""
Model Service for Stitch03 Fine-tuned Drug Interaction Model
Loads and manages the Hugging Face model for response generation

This module provides:
- load_model: Load and cache the Stitch03/drug_interaction_model
- generate_response: Generate responses using the fine-tuned model
- is_model_available: Check if model is loaded and ready
- Automatic fallback handling for missing dependencies
"""

import logging
from typing import Optional

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None

logger = logging.getLogger(__name__)

# Global model cache
_model = None
_tokenizer = None
_pipeline = None


def load_model(model_name: str = "Stitch03/drug_interaction_model", device: Optional[str] = None):
    """
    Load the fine-tuned model from Hugging Face
    
    Args:
        model_name: Hugging Face model identifier
        device: Device to load model on ('cuda', 'cpu', or None for auto)
    
    Returns:
        Tuple of (model, tokenizer, pipeline)
    """
    global _model, _tokenizer, _pipeline
    
    if _model is not None and _tokenizer is not None:
        logger.info("Model already loaded, reusing cached instance")
        return _model, _tokenizer, _pipeline
    
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
        
        # Ensure torch is available
        if not TORCH_AVAILABLE or torch is None:
            raise ImportError("torch is required for model loading")
        
        # Determine device
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            else:
                device = "cpu"
        
        logger.info(f"Loading model {model_name} on device: {device}")
        
        # Load tokenizer
        _tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        
        # Load model
        _model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            device_map="auto" if device == "cuda" else None,
        )
        
        if device == "cpu":
            _model = _model.to(device)
        
        # Create pipeline for generation
        _pipeline = pipeline(
            "text-generation",
            model=_model,
            tokenizer=_tokenizer,
            device=0 if device == "cuda" else -1,
            return_full_text=False,
        )
        
        logger.info(f"✓ Model {model_name} loaded successfully (training loss: 0.3)")
        return _model, _tokenizer, _pipeline
        
    except Exception as e:
        logger.error(f"Failed to load model {model_name}: {str(e)}")
        logger.warning("Falling back to template-based generation")
        return None, None, None


def generate_response(context: str, query: str, max_length: int = 256, temperature: float = 0.7, use_context: bool = True) -> Optional[str]:
    """
    Generate response using the fine-tuned model
    
    Args:
        context: Retrieved context from RAG
        query: User query
        max_length: Maximum generation length
        temperature: Sampling temperature
    
    Returns:
        Generated response text, or None if model unavailable
    """
    global _model, _tokenizer, _pipeline
    
    # Try to load model if not already loaded
    if _model is None or _tokenizer is None:
        try:
            load_model()
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return None
    
    if _pipeline is None or _model is None or _tokenizer is None:
        logger.warning("Model not available after load attempt")
        return None
    
    try:
        # Create prompt for the model - adjust format based on whether context is used
        query_lower = query.lower()
        is_what_is = any(word in query_lower for word in ['what is', 'tell me about', 'describe', 'explain'])
        
        if not use_context or not context or context.strip() == "":
            # Direct model generation without context (Step 1 of flow)
            prompt = f"""You are Dr. Stitch, a medical AI assistant. Answer the medical question based on your training knowledge.

Question: {query}

Answer the question clearly and accurately. If you're uncertain, say so.

Answer:"""
        elif is_what_is:
            # For "what is" queries, prioritize uses/indications, structure better
            prompt = f"""You are Dr. Stitch, a medical AI assistant. Answer the question clearly and concisely based ONLY on the provided context. DO NOT make up information not in the context. If information is missing, say so.

Context:
{context}

Question: {query}

CRITICAL RULES:
- Only use information from the context above
- Do NOT add claims not in the context
- Focus on primary uses and indications
- Keep interactions/risks brief if mentioned

Answer:"""
        else:
            # Standard prompt for other queries with strict evidence grounding
            prompt = f"""You are Dr. Stitch, a medical AI assistant. Answer the question based ONLY on the provided context. DO NOT invent or assume information not explicitly stated in the context.

Context:
{context}

Question: {query}

CRITICAL RULES:
- Only use facts from the context provided above
- Paraphrase the context, but DO NOT add any information not in the context
- If the context doesn't contain the answer, say "I don't have sufficient information"
- Do NOT make up drug interactions, mechanisms, or medical claims
- Be precise and evidence-based
- If the context mentions "lactic acidosis", use that exact term - do not substitute with other mechanisms

Answer:"""
        
        logger.debug(f"Generating with prompt length: {len(prompt)}")
        
        # Generate response with repetition penalty to prevent loops
        outputs = _pipeline(
            prompt,
            max_new_tokens=min(max_length, 200),  # Limit to prevent excessive repetition
            temperature=temperature,
            do_sample=True,
            top_p=0.9,
            repetition_penalty=1.2,  # Penalize repetition
            pad_token_id=_tokenizer.eos_token_id if _tokenizer.eos_token_id is not None else _tokenizer.pad_token_id,
            eos_token_id=_tokenizer.eos_token_id,
        )
        
        # Extract generated text
        if outputs and len(outputs) > 0:
            generated_text = outputs[0].get('generated_text', '')
            if isinstance(generated_text, list):
                generated_text = generated_text[0] if generated_text else ''
            generated_text = str(generated_text).strip()
            
            # Clean up the response (remove prompt if model included it)
            if "Answer:" in generated_text:
                generated_text = generated_text.split("Answer:")[-1].strip()
            
            # Deduplicate repetitive sentences (better algorithm)
            sentences = [s.strip() for s in generated_text.split('.') if s.strip()]
            unique_sentences = []
            seen_normalized = set()
            
            for sentence in sentences:
                # Normalize sentence for comparison (lowercase, remove extra spaces)
                sentence_normalized = ' '.join(sentence.lower().split())
                
                # Skip if we've seen this exact sentence before
                if sentence_normalized in seen_normalized:
                    continue
                
                # Check for very similar sentences (80% word overlap)
                is_duplicate = False
                for seen in seen_normalized:
                    seen_words = set(seen.split())
                    current_words = set(sentence_normalized.split())
                    if len(seen_words) > 0 and len(current_words) > 0:
                        overlap = len(seen_words.intersection(current_words))
                        similarity = overlap / max(len(seen_words), len(current_words))
                        if similarity > 0.8:  # 80% similarity threshold
                            is_duplicate = True
                            break
                
                if not is_duplicate:
                    seen_normalized.add(sentence_normalized)
                    unique_sentences.append(sentence)
                
                # Safety: stop if we've collected enough unique content (prevent excessive loops)
                if len(unique_sentences) >= 10:
                    break
            
            generated_text = '. '.join(unique_sentences)
            if generated_text and not generated_text.endswith('.'):
                generated_text += '.'
            
            logger.debug(f"Generated text length: {len(generated_text)}, sentences: {len(unique_sentences)}")
            return generated_text if generated_text else None
        else:
            logger.warning("Model returned empty output")
            return None
            
    except Exception as e:
        logger.error(f"Error during generation: {str(e)}", exc_info=True)
        return None


def is_model_available() -> bool:
    """Check if model is loaded and available"""
    return _model is not None and _tokenizer is not None

