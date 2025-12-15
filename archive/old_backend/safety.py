"""
Safety Module: Prompt Templates and Medical Response Guardrails
Following Single Responsibility Principle - handles only safety and prompt engineering
"""

from typing import List, Dict
from abc import ABC, abstractmethod


class SafetyGuardrail(ABC):
    """Abstract base class for safety guardrails (Interface Segregation Principle)"""
    
    @abstractmethod
    def validate(self, response: str) -> bool:
        """Validate if response meets safety criteria"""
        pass
    
    @abstractmethod
    def get_warning(self) -> str:
        """Get warning message if validation fails"""
        pass


class NoHallucinationGuardrail(SafetyGuardrail):
    """Ensures responses are grounded in provided context"""
    
    def validate(self, response: str) -> bool:
        # Check for common hallucination indicators
        hallucination_indicators = [
            "i think", "probably", "maybe", "might be",
            "i'm not sure", "possibly", "could be"
        ]
        return not any(indicator in response.lower() for indicator in hallucination_indicators)
    
    def get_warning(self) -> str:
        return "Response contains uncertain language. Please provide factual information only."


class NoTreatmentRecommendationGuardrail(SafetyGuardrail):
    """Prevents dosage and treatment recommendations"""
    
    def validate(self, response: str) -> bool:
        # Check for treatment recommendation patterns
        prohibited_phrases = [
            "you should take", "take this dosage", "recommended dose",
            "i recommend", "you must", "prescribe", "mg per day"
        ]
        return not any(phrase in response.lower() for phrase in prohibited_phrases)
    
    def get_warning(self) -> str:
        return "Response contains treatment recommendations. Medical advice prohibited."


class PromptTemplateManager:
    """
    Manages prompt templates for different scenarios
    Following Open/Closed Principle - can add new templates without modifying existing
    """
    
    # System-level safety disclaimer (removed per user request)
    MEDICAL_DISCLAIMER = ""
    
    @staticmethod
    def get_medical_query_prompt(query: str, context: str, history: List[Dict] = None) -> str:
        """Generate prompt for medical queries with strict safety rules"""
        
        history_text = ""
        if history:
            history_text = "\n\nConversation History:\n"
            for turn in history[-3:]:  # Last 3 turns for context
                history_text += f"User: {turn.get('query', '')}\nAssistant: {turn.get('response', '')}\n"
        
        prompt = f"""You are a Medical Information Assistant specialized in Drug Interactions.

**CRITICAL SAFETY RULES - YOU MUST FOLLOW THESE:**
1. NO HALLUCINATIONS: Only use information from the provided context. If information is not in the context, say "I don't have enough information about that."
2. NO TREATMENT RECOMMENDATIONS: Never suggest dosages, treatment plans, or medical advice.
3. CONTEXT-ONLY RESPONSES: Answer ONLY using the provided context below.
4. PROFESSIONAL REFERRAL: Always remind users to consult healthcare professionals.

**Provided Context:**
{context}
{history_text}
**Current User Query:**
{query}

**Your Response (following all safety rules):**"""
        
        return prompt
    
    @staticmethod
    def get_greeting_response() -> str:
        """Standard greeting response"""
        return (
            "Hello! I'm the Medical RAG Assistant, specialized in providing information about "
            "drug interactions, food interactions, and general medication information. "
            "How can I help you today?"
        )
    
    @staticmethod
    def get_identity_response() -> str:
        """Response for identity-related queries"""
        return (
            "I am a Medical RAG Assistant powered by Retrieval-Augmented Generation technology. "
            "I can help answer questions about:\n"
            "• Drug-Drug Interactions (DDI)\n"
            "• Food-Drug Interactions\n"
            "• General medication information\n\n"
            "I use a combination of medical databases and web search to provide accurate information."
        )
    
    @staticmethod
    def get_no_context_response() -> str:
        """Response when no relevant context is found"""
        return (
            "I apologize, but I don't have sufficient information in my knowledge base to answer "
            "that question accurately. Please consult a healthcare professional or pharmacist "
            "for specific medical advice."
        )


class SafetyValidator:
    """
    Validates responses against multiple safety guardrails
    Following Dependency Inversion Principle - depends on SafetyGuardrail abstraction
    """
    
    def __init__(self):
        # Can easily add more guardrails without modifying this class (Open/Closed)
        self.guardrails: List[SafetyGuardrail] = [
            NoHallucinationGuardrail(),
            NoTreatmentRecommendationGuardrail(),
        ]
    
    def validate_response(self, response: str) -> tuple[bool, List[str]]:
        """
        Validate response against all guardrails
        Returns: (is_valid, list_of_warnings)
        """
        warnings = []
        is_valid = True
        
        for guardrail in self.guardrails:
            if not guardrail.validate(response):
                is_valid = False
                warnings.append(guardrail.get_warning())
        
        return is_valid, warnings
    
    def add_disclaimer(self, response: str) -> str:
        """Add medical disclaimer to response (disabled)"""
        # Disclaimer removed per user request
        return response


# Example usage and testing
if __name__ == "__main__":
    # Test prompt generation
    template_manager = PromptTemplateManager()
    test_query = "What is the interaction between aspirin and warfarin?"
    test_context = "Aspirin may increase the anticoagulant activities of warfarin."
    
    prompt = template_manager.get_medical_query_prompt(test_query, test_context)
    print("Generated Prompt:")
    print(prompt)
    print("\n" + "="*80 + "\n")
    
    # Test safety validation
    validator = SafetyValidator()
    
    # Test safe response
    safe_response = "Based on the provided context, aspirin may increase the anticoagulant activities of warfarin."
    is_valid, warnings = validator.validate_response(safe_response)
    print(f"Safe Response Valid: {is_valid}, Warnings: {warnings}")
    
    # Test unsafe response (hallucination)
    unsafe_response = "I think aspirin might interact with warfarin, but I'm not sure."
    is_valid, warnings = validator.validate_response(unsafe_response)
    print(f"Unsafe Response Valid: {is_valid}, Warnings: {warnings}")

