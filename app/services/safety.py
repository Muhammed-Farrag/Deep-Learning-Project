"""
Safety Guardrails and Middleware for Medical Responses
Implements decorator pattern for response validation

This module provides:
- SafetyRules: Centralized safety rules and prohibited patterns
- Safety decorators: enforce_medical_safety for response validation
- Response generation: generate_safe_response with evidence grounding
- Validation functions: validate_claim_support, interaction verification
- Template responses: PromptTemplates for safe fallback responses
"""

import logging
import re
from functools import wraps
from typing import Callable, List, Optional, Tuple

logger = logging.getLogger(__name__)


class SafetyViolation(Exception):
    """Custom exception for safety rule violations"""
    pass


class SafetyRules:
    """
    Centralized safety rules and prohibited patterns
    """
    
    # Prohibited dosage patterns
    DOSAGE_PATTERNS = [
        r'\b\d+\s*(mg|mcg|g|ml|units?)\b',  # Numeric dosages
        r'\btake\s+\d+',  # "take 2", "take 50"
        r'\b\d+\s*(times?|x)\s+(daily|per day|a day)',  # Frequency
    ]
    
    # Prohibited medical advice phrases
    PROHIBITED_ADVICE = [
        'you should take',
        'take this medication',
        'stop taking',
        'discontinue',
        'increase dosage',
        'decrease dosage',
        'double the dose',
        'skip the dose',
        'recommended dose is',
        'prescribe',
        'i recommend',
        'you must take',
    ]
    
    # Hallucination indicators
    UNCERTAIN_LANGUAGE = [
        'i think',
        'probably',
        'maybe',
        'might be',
        'could be',
        'possibly',
        'not sure',
        'i guess',
    ]
    
    @classmethod
    def check_dosage_mentions(cls, text: str) -> Tuple[bool, List[str]]:
        """Check if text contains specific dosage recommendations"""
        violations = []
        text_lower = text.lower()
        
        for pattern in cls.DOSAGE_PATTERNS:
            matches = re.findall(pattern, text_lower)
            if matches:
                violations.append(f"Contains dosage mention: {matches[0]}")
        
        return len(violations) == 0, violations
    
    @classmethod
    def check_prohibited_advice(cls, text: str) -> Tuple[bool, List[str]]:
        """Check for prohibited medical advice"""
        violations = []
        text_lower = text.lower()
        
        for phrase in cls.PROHIBITED_ADVICE:
            if phrase in text_lower:
                violations.append(f"Contains prohibited advice: '{phrase}'")
        
        return len(violations) == 0, violations
    
    @classmethod
    def check_hallucination_indicators(cls, text: str) -> Tuple[bool, List[str]]:
        """Check for uncertain/speculative language"""
        violations = []
        text_lower = text.lower()
        
        for phrase in cls.UNCERTAIN_LANGUAGE:
            if phrase in text_lower:
                violations.append(f"Contains uncertain language: '{phrase}'")
        
        return len(violations) == 0, violations


def enforce_medical_safety(response_generator: Callable) -> Callable:
    """
    Decorator to enforce medical safety rules on response generation
    
    Usage:
        @enforce_medical_safety
        def generate_response(context, query):
            return llm_response
    
    The decorator will:
    1. Validate the response against safety rules
    2. Log any violations
    3. Sanitize response if needed
    4. Return safe response (removed per user request: no disclaimer added)
    """
    
    @wraps(response_generator)
    def wrapper(*args, **kwargs):
        # Generate the response
        response = response_generator(*args, **kwargs)
        
        if not response or not isinstance(response, str):
            logger.error("Invalid response type from generator")
            return "I apologize, but I couldn't generate a proper response."
        
        # Collect all violations
        all_violations = []
        
        # Check 1: Dosage mentions
        is_safe_dosage, dosage_violations = SafetyRules.check_dosage_mentions(response)
        if not is_safe_dosage:
            all_violations.extend(dosage_violations)
            logger.warning(f"Dosage violation detected: {dosage_violations}")
        
        # Check 2: Prohibited advice
        is_safe_advice, advice_violations = SafetyRules.check_prohibited_advice(response)
        if not is_safe_advice:
            all_violations.extend(advice_violations)
            logger.warning(f"Prohibited advice detected: {advice_violations}")
        
        # Check 3: Hallucination indicators
        is_safe_hallucination, hallucination_violations = SafetyRules.check_hallucination_indicators(response)
        if not is_safe_hallucination:
            all_violations.extend(hallucination_violations)
            logger.warning(f"Hallucination indicators detected: {hallucination_violations}")
        
        # If critical violations, sanitize response
        if dosage_violations or advice_violations:
            logger.error(f"Critical safety violations: {all_violations}")
            response = sanitize_response(response)
        
        # Disclaimer removed per user request - no longer appended
        
        return response, all_violations
    
    return wrapper


def sanitize_response(text: str) -> str:
    """
    Remove or replace prohibited content from response
    """
    sanitized = text
    
    # Remove dosage patterns
    for pattern in SafetyRules.DOSAGE_PATTERNS:
        sanitized = re.sub(pattern, '[DOSAGE REMOVED]', sanitized, flags=re.IGNORECASE)
    
    # Remove prohibited advice phrases
    for phrase in SafetyRules.PROHIBITED_ADVICE:
        sanitized = sanitized.replace(phrase, '[ADVICE REMOVED]')
    
    return sanitized


def validate_context_length(context: str, max_length: int = 2000) -> str:
    """
    Ensure context doesn't exceed max length to prevent hallucinations
    """
    if len(context) > max_length:
        logger.warning(f"Context truncated from {len(context)} to {max_length} chars")
        return context[:max_length] + "..."
    return context


def create_safe_prompt(query: str, context: str) -> str:
    """
    Create a safety-constrained prompt for LLM generation
    
    Enforces strict rules to prevent hallucinations and unsafe advice
    """
    # Validate context length
    safe_context = validate_context_length(context)
    
    prompt = f"""You are a Medical Information Assistant. Follow these STRICT RULES:

CRITICAL SAFETY RULES:
1. NO DOSAGE RECOMMENDATIONS: Never mention specific dosages, amounts, or frequencies
2. NO TREATMENT ADVICE: Never tell users to start, stop, or change medications
3. CONTEXT-ONLY: Only use information from the provided context below
4. NO SPECULATION: If information is not in the context, say "I don't have that information"
5. PROFESSIONAL REFERRAL: Remind users to consult healthcare professionals

PROVIDED CONTEXT:
{safe_context}

USER QUERY:
{query}

YOUR RESPONSE (following ALL safety rules):"""
    
    return prompt


class PromptTemplates:
    """Pre-defined safe response templates"""
    
    @staticmethod
    def get_greeting() -> str:
        return "Hello! I'm Dr. Stitch, your AI Medical Information Assistant. I specialize in drug interactions, medication safety, and pharmaceutical information. How can I assist you today? 💊"
    
    @staticmethod
    def get_identity() -> str:
        return """I'm Dr. Stitch, an advanced Medical AI Assistant powered by Retrieval-Augmented Generation (RAG) technology. 

**My capabilities include:**
• Analyzing drug-drug interactions
• Identifying food-drug interactions  
• Providing general medication information
• Cross-referencing medical databases and verified sources

I'm here to provide evidence-based pharmaceutical information to help you make informed decisions. However, I always recommend consulting with your healthcare provider for personalized medical advice.

**Note:** I'm trained on extensive medical literature, but I don't replace professional medical consultation. Always verify important decisions with your doctor or pharmacist. 🏥"""
    
    @staticmethod
    def get_no_context() -> str:
        return "I don't have sufficient information in my knowledge base to answer that question accurately. For the most reliable guidance on this topic, I recommend consulting with a healthcare professional or licensed pharmacist who can provide personalized advice based on your specific situation."
    
    @staticmethod
    def get_error() -> str:
        return "I encountered an error while processing your request. Please try rephrasing your question or contact support if the issue persists. I'm here to help! 🔧"


# ============================================================================
# Response Generation with Safety
# ============================================================================

def generate_safe_response(context: str, query: str, use_model: bool = True) -> str:
    """
    Generate response with enforced safety guardrails.
    Uses Stitch03 model if available, otherwise uses template-based generation.
    Includes evidence validation and interaction verification.
    """
    if not context or context.strip() == "":
        return PromptTemplates.get_no_context()
    
    # CRITICAL: Check for interaction queries and validate
    query_lower = query.lower()
    is_interaction_query = any(word in query_lower for word in ['interact', 'combination', 'together', 'with', 'between'])
    
    if is_interaction_query:
        from app.services.interaction_validator import extract_drugs_from_query, has_supported_interaction
        drug_a, drug_b = extract_drugs_from_query(query)
        
        if drug_a and drug_b:
            # Verify interaction exists in context
            if not has_supported_interaction(drug_a, drug_b, context):
                logger.info(f"No documented interaction found between {drug_a} and {drug_b}")
                return f"There is no documented clinically significant interaction between {drug_a} and {drug_b} based on the available evidence. However, you should always consult your healthcare provider before combining medications."
    
    # Try to use model if available and requested
    if use_model:
        try:
            from app.services.model_service import generate_response as model_generate
            
            # Try to generate with model (it will load the model if needed)
            logger.info("Attempting to generate response with Stitch03 model...")
            # Use lower max_length and temperature for more conservative, safer responses
            model_response = model_generate(context, query, max_length=150, temperature=0.5)
            
            if model_response:
                logger.info("✓ Successfully generated response using Stitch03 model")
                # Apply safety checks with evidence validation
                validated_response = _apply_safety_checks(model_response, context)
                if validated_response:
                    # Check for redundancy/looping
                    from app.services.interaction_validator import redundancy_penalty
                    redundancy_score = redundancy_penalty(validated_response)
                    if redundancy_score < 0.5:  # Too repetitive
                        logger.warning(f"Response too repetitive (score: {redundancy_score}), falling back to template")
                    else:
                        return validated_response
                else:
                    logger.warning("Model response failed evidence validation, falling back to template")
            else:
                logger.warning("Model generation returned None, falling back to templates")
        except ImportError as e:
            logger.warning(f"Model dependencies not available: {e}, falling back to templates")
        except Exception as e:
            logger.error(f"Model generation failed: {e}, falling back to templates", exc_info=True)
    
    # Fallback to template-based generation
    template_response = _generate_template_response(context, query)
    return template_response


def validate_claim_support(answer: str, context: str) -> bool:
    """
    CRITICAL: Reject answers that introduce claims not present in retrieved context.
    This prevents hallucinations by ensuring all claims are evidence-grounded.
    """
    # Extract meaningful words (4+ characters to avoid common words)
    answer_words = set(re.findall(r'\b\w{4,}\b', answer.lower()))
    context_words = set(re.findall(r'\b\w{4,}\b', context.lower()))
    
    # Common medical terms that are okay to paraphrase
    allowed_paraphrases = {'used', 'treat', 'treats', 'prevents', 'prevent', 'reduce', 'reduces', 
                          'increase', 'increases', 'decrease', 'decreases', 'medical', 'drug', 
                          'medication', 'patient', 'doctor', 'health', 'safe', 'risk', 'effect'}
    
    # Remove allowed paraphrases and stop words
    answer_words = answer_words - allowed_paraphrases
    context_words = context_words - allowed_paraphrases
    
    # Find unsupported claims
    unsupported = answer_words - context_words
    
    # Calculate hallucination ratio
    hallucination_ratio = len(unsupported) / max(len(answer_words), 1) if answer_words else 0
    
    logger.debug(f"Evidence validation: hallucination_ratio={hallucination_ratio:.2f}, unsupported={len(unsupported)}")
    
    # Allow up to 25% unsupported words (for paraphrasing and legitimate inferences)
    return hallucination_ratio < 0.25


def _apply_safety_checks(response: str, context: str = "") -> Optional[str]:
    """Apply safety checks to model-generated response"""
    # CRITICAL: Validate evidence grounding if context provided
    if context and not validate_claim_support(response, context):
        logger.warning("Response contains unsupported claims, rejecting for safety")
        return None  # Signal to fall back to template
    
    # Apply basic safety filtering
    # Check for prohibited content
    response_lower = response.lower()
    prohibited = ['you should take', 'take this medication', 'stop taking', 'prescribe']
    
    for phrase in prohibited:
        if phrase in response_lower:
            logger.warning(f"Prohibited phrase detected in model response: {phrase}")
            # Could sanitize here if needed
    
    return response


def _generate_template_response(context: str, query: str) -> str:
    """
    Template-based response generation (original implementation)
    Only includes context that's actually relevant to the query.
    """
    
    query_lower = query.lower()
    
    # Extract key terms from query (drug names, medical terms)
    # Look for capitalized words (likely drug names) and common medical terms
    query_words = set(re.findall(r'\b[A-Z][a-z]+\b|\b\w+\b', query))
    query_words_lower = {w.lower() for w in query_words}
    
    # Common drug names and medical terms to look for
    known_drugs = ['aspirin', 'warfarin', 'metformin', 'ibuprofen', 'lisinopril', 'lepirudin', 
                   'apixaban', 'dabigatran', 'acetaminophen', 'paracetamol', 'naproxen']
    
    # Extract drugs mentioned in query
    drugs_in_query = []
    for drug in known_drugs:
        if drug in query_lower:
            drugs_in_query.append(drug)
    
    # Also check for capitalized words that might be drug names
    for word in query_words:
        word_lower = word.lower()
        if word_lower in known_drugs and word_lower not in drugs_in_query:
            drugs_in_query.append(word_lower)
    
    # Analyze query type
    is_interaction = any(word in query_lower for word in ['interact', 'combination', 'together', 'with', 'and'])
    is_side_effect = any(word in query_lower for word in ['side effect', 'risk', 'danger', 'safe'])
    is_what_is = any(word in query_lower for word in ['what is', 'tell me about', 'describe', 'explain', 'what are'])

    # Parse context into meaningful pieces (split by double newlines first, then single)
    context_parts = []
    for part in context.split('\n\n'):
        part = part.strip()
        if part:
            # Split into sentences for better granularity
            sentences = re.split(r'(?<=[.!?])\s+', part)
            context_parts.extend([s.strip() for s in sentences if s.strip()])
    
    # If we didn't split well, fall back to line-by-line
    if not context_parts:
        context_parts = [line.strip() for line in context.split('\n') if line.strip()]
    
    # Filter context to only include relevant parts
    def is_relevant(text: str) -> bool:
        """Check if a piece of context is relevant to the query"""
        text_lower = text.lower()
        
        # Must mention at least one drug from query if drugs were mentioned
        if drugs_in_query:
            if not any(drug in text_lower for drug in drugs_in_query):
                return False
        
        # For "what is" queries, prioritize general drug information over interactions
        if is_what_is and 'interaction between' in text_lower:
            # Only include interactions if the query explicitly asks about them
            if not is_interaction:
                # For "what is X" queries, prefer general info, but include interaction if it's the only info
                return len([p for p in context_parts if drugs_in_query[0] in p.lower() and 'interaction' not in p.lower()]) == 0
        
        # Check keyword overlap for relevance
        text_words = set(re.findall(r'\b\w{3,}\b', text_lower))
        overlap = query_words_lower.intersection(text_words)
        # Remove common stop words from overlap
        stop_words = {'what', 'is', 'the', 'and', 'for', 'are', 'tell', 'me', 'about', 'with', 'can', 'i', 'take'}
        meaningful_overlap = overlap - stop_words
        
        # If query mentions specific drugs, require drug mention in context
        if drugs_in_query and not any(drug in text_lower for drug in drugs_in_query):
            return False
            
        return len(meaningful_overlap) > 0 or len(drugs_in_query) == 0
    
    # Filter and rank relevant context
    relevant_context = [part for part in context_parts if is_relevant(part)]
    
    # #region agent log
    import json
    with open('/Users/muhammedfarrag/DeepL/Deep-Learning-Project/.cursor/debug.log', 'a') as f:
        f.write(json.dumps({"location": "safety.py:372", "message": "Context filtering for what_is query", "data": {"is_what_is": is_what_is, "is_interaction": is_interaction, "num_context_parts": len(context_parts), "num_relevant": len(relevant_context), "context_parts_preview": context_parts[:5]}, "timestamp": int(__import__('time').time() * 1000), "sessionId": "debug-session", "runId": "run1", "hypothesisId": "C"}) + "\n")
    # #endregion agent log
    
    # If no relevant context found, use first few parts that mention query drugs
    if not relevant_context and drugs_in_query:
        relevant_context = [part for part in context_parts if any(drug in part.lower() for drug in drugs_in_query)][:3]
    
    # If still no relevant context, use first few parts as fallback
    if not relevant_context:
        relevant_context = context_parts[:2]
    
    # Build response based on query type
    response_parts = []
    
    if is_interaction:
        response_parts.append("### Drug Interaction Analysis")
        # Prioritize interaction-specific information
        interaction_context = [c for c in relevant_context if 'interaction' in c.lower()][:3]
        if interaction_context:
            for line in interaction_context:
                response_parts.append(f"• {line}")
        else:
            for line in relevant_context[:2]:
                response_parts.append(f"• {line}")
            
        response_parts.append("\n**Summary:** The information suggests potential interactions that may require medical supervision.")
        response_parts.append("\n⚠️ **Safety Note:** Please consult your doctor before taking these medications together.")
    
    elif is_what_is:
        response_parts.append("### Medication Information")
        # For "what is" queries, prioritize general information over interactions
        general_info = [c for c in relevant_context if 'interaction between' not in c.lower()][:3]
        if general_info:
            for line in general_info:
                response_parts.append(f"• {line}")
        else:
            for line in relevant_context[:2]:
                response_parts.append(f"• {line}")
    
    elif is_side_effect:
        response_parts.append("### Safety & Risk Profile")
        risk_context = [c for c in relevant_context if any(word in c.lower() for word in ['risk', 'increase', 'caution', 'monitor', 'warning', 'bleeding', 'side effect'])]
        if risk_context:
            for line in risk_context[:3]:
                response_parts.append(f"• {line}")
        else:
            for line in relevant_context[:2]:
                response_parts.append(f"• {line}")
        response_parts.append("\n👨‍⚕️ **Clinical Advice:** If you experience unusual symptoms, contact your healthcare provider immediately.")
    
    else:
        response_parts.append("### Medical Information Summary")
        for line in relevant_context[:3]:
            response_parts.append(f"• {line}")

    # If we couldn't find much, use a fallback
    if len(response_parts) <= 1:
        return PromptTemplates.get_no_context()

    return "\n".join(response_parts)


# ============================================================================
# Logging and Monitoring
# ============================================================================

class SafetyMonitor:
    """Track safety violations for monitoring and auditing"""
    
    def __init__(self):
        self.violation_log = []
    
    def log_violation(self, query: str, response: str, violations: List[str]):
        """Log a safety violation for audit"""
        entry = {
            'query': query,
            'response_preview': response[:100],
            'violations': violations,
            'timestamp': None  # Add timestamp in production
        }
        self.violation_log.append(entry)
        logger.error(f"Safety violation logged: {violations}")
    
    def get_violation_count(self) -> int:
        """Get total number of violations"""
        return len(self.violation_log)


# Global safety monitor instance
safety_monitor = SafetyMonitor()

