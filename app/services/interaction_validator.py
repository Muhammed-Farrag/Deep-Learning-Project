"""
Medical Interaction Validator
Prevents hallucinated drug interactions and enforces evidence grounding

This module provides:
- has_supported_interaction: Verify interactions are documented in context
- extract_drugs_from_query: Extract drug names from user queries
- classify_aspirin_use: Classify aspirin context (antiplatelet vs analgesic)
- redundancy_penalty: Detect repetitive/looping text
"""

import logging
import re
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


def has_supported_interaction(drug_a: str, drug_b: str, context: str) -> bool:
    """
    Verify that an interaction between two drugs is actually documented in context.
    Prevents hallucinated interactions.
    
    Args:
        drug_a: First drug name
        drug_b: Second drug name
        context: Retrieved context to search
        
    Returns:
        True if interaction is supported by context, False otherwise
    """
    context_lower = context.lower()
    drug_a_lower = drug_a.lower()
    drug_b_lower = drug_b.lower()
    
    # Patterns that indicate a documented interaction
    patterns = [
        rf"interaction between {re.escape(drug_a_lower)} and {re.escape(drug_b_lower)}",
        rf"{re.escape(drug_a_lower)} .* (?:may|can|will) (?:increase|decrease|affect) .* {re.escape(drug_b_lower)}",
        rf"{re.escape(drug_b_lower)} .* (?:may|can|will) (?:increase|decrease|affect) .* {re.escape(drug_a_lower)}",
        rf"combined use of {re.escape(drug_a_lower)} and {re.escape(drug_b_lower)}",
        rf"combining {re.escape(drug_a_lower)} .* with {re.escape(drug_b_lower)}",
        rf"when {re.escape(drug_a_lower)} is combined with {re.escape(drug_b_lower)}",
    ]
    
    for pattern in patterns:
        if re.search(pattern, context_lower):
            return True
    
    return False


def extract_drugs_from_query(query: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Extract drug names from interaction query.
    Returns tuple of (drug_a, drug_b) or (None, None) if can't determine.
    """
    query_lower = query.lower()
    
    # Common drug names to look for
    known_drugs = [
        'aspirin', 'warfarin', 'metformin', 'ibuprofen', 'lisinopril',
        'lepirudin', 'apixaban', 'dabigatran', 'alcohol', 'acetaminophen',
        'naproxen', 'leuprolide', 'cefazolin', 'cetuximab', 'pozelimab'
    ]
    
    # Look for "between X and Y" or "X with Y" patterns
    between_match = re.search(r'between\s+(\w+)\s+and\s+(\w+)', query_lower)
    if between_match:
        drug_a = between_match.group(1).strip()
        drug_b = between_match.group(2).strip()
        # Verify these are actual drug names
        if any(drug in drug_a.lower() for drug in known_drugs) or len(drug_a) > 4:
            if any(drug in drug_b.lower() for drug in known_drugs) or len(drug_b) > 4:
                return drug_a, drug_b
    
    # Look for "X with Y" pattern
    with_match = re.search(r'(\w+)\s+with\s+(\w+)', query_lower)
    if with_match:
        drug_a = with_match.group(1).strip()
        drug_b = with_match.group(2).strip()
        if any(drug in drug_a.lower() for drug in known_drugs) or len(drug_a) > 4:
            if any(drug in drug_b.lower() for drug in known_drugs) or len(drug_b) > 4:
                return drug_a, drug_b
    
    # Try to extract any two capitalized words (likely drug names)
    capitalized_words = re.findall(r'\b[A-Z][a-z]+\b', query)
    if len(capitalized_words) >= 2:
        return capitalized_words[0], capitalized_words[1]
    
    return None, None


def classify_aspirin_use(context: str) -> str:
    """
    Classify aspirin use context to prevent dose-related errors.
    Returns: 'antiplatelet', 'analgesic', or 'unknown'
    """
    context_lower = context.lower()
    
    if 'low dose' in context_lower or 'antiplatelet' in context_lower or 'prevent.*clot' in context_lower:
        return 'antiplatelet'
    if 'pain' in context_lower or 'inflammation' in context_lower or 'fever' in context_lower:
        return 'analgesic'
    
    return 'unknown'


def redundancy_penalty(text: str) -> float:
    """
    Calculate redundancy penalty to detect looping/repetitive text.
    Returns value between 0.0 (highly repetitive) and 1.0 (all unique).
    """
    sentences = [s.strip() for s in re.split(r'[.!?]', text) if s.strip()]
    if not sentences:
        return 1.0
    
    # Normalize sentences for comparison
    normalized = []
    for sentence in sentences:
        normalized_sent = ' '.join(sentence.lower().split())
        normalized.append(normalized_sent)
    
    unique_count = len(set(normalized))
    return unique_count / len(normalized) if normalized else 1.0

