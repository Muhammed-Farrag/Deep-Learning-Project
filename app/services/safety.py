"""
Safety Guardrails and Middleware for Medical Responses
Implements decorator pattern for response validation
"""

import re
from functools import wraps
from typing import Tuple, List, Callable
import logging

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

@enforce_medical_safety
def generate_safe_response(context: str, query: str) -> str:
    """
    Generate response with enforced safety guardrails
    
    This is a simplified generator. In production, this would call your
    fine-tuned LLM (Stitch03/drug_interaction_model)
    
    Args:
        context: Retrieved context from RAG pipeline
        query: User query
        
    Returns:
        Safe, validated response
    """
    if not context:
        return PromptTemplates.get_no_context()
    
    # Analyze query type for better response formatting
    query_lower = query.lower()
    
    # Detect question type
    is_interaction_query = any(word in query_lower for word in ['interact', 'combination', 'together', 'with'])
    is_what_query = query_lower.startswith(('what', 'tell me about', 'explain'))
    is_can_query = query_lower.startswith(('can i', 'is it safe', 'should i'))
    
    # Parse context into sentences
    sentences = [s.strip() for s in context.split('.') if s.strip()]
    
    # Build intelligent response
    if is_interaction_query:
        # Interaction query - emphasize safety
        primary_info = sentences[0] if sentences else context
        response = f"**Drug Interaction Information:**\n\n{primary_info}."
        
        if len(sentences) > 1:
            response += f"\n\n**Additional Context:** {sentences[1]}."
        
        response += "\n\n⚠️ **Important:** If you're currently taking these medications, please consult your healthcare provider for personalized guidance."
    
    elif is_what_query:
        # Information query - provide comprehensive answer
        response = "**Medical Information:**\n\n"
        for i, sentence in enumerate(sentences[:2]):  # Top 2 most relevant
            response += f"{sentence}.\n\n"
        
        if len(sentences) > 2:
            response += "📚 **Additional Details:** " + sentences[2] + "."
    
    elif is_can_query:
        # Safety query - be cautious
        response = f"**Safety Consideration:**\n\n{sentences[0]}."
        
        if len(sentences) > 1:
            response += f"\n\n{sentences[1]}."
        
        response += "\n\n👨‍⚕️ **Recommendation:** Always consult with your doctor or pharmacist before combining medications or changing your treatment plan."
    
    else:
        # General query - provide clean, formatted response
        response = f"Based on available medical information:\n\n{sentences[0]}."
        
        if len(sentences) > 1:
            response += f"\n\n{sentences[1]}."
    
    return response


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

