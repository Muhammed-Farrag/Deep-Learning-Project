"""
LangChain-based RAG Pipeline
Uses LangChain for better retrieval and generation orchestration

This module provides:
- Stitch03LLM: LangChain LLM wrapper for Stitch03 model
- FAISSRetriever: Custom retriever wrapping FAISSEngine
- LangChainRAG: Complete LangChain-based RAG pipeline

Supports both new and old LangChain versions for compatibility.
"""

import logging
from typing import Dict, List, Optional

try:
    # Try newer LangChain imports (v0.1+)
    from langchain_core.documents import Document
    from langchain_core.retrievers import BaseRetriever
    from langchain_core.prompts import PromptTemplate
    LANGCHAIN_AVAILABLE = True
    LANGCHAIN_VERSION = "new"
except ImportError:
    try:
        # Fallback to older LangChain imports
        from langchain.schema import Document
        from langchain.retrievers import BaseRetriever
        from langchain.prompts import PromptTemplate
        LANGCHAIN_AVAILABLE = True
        LANGCHAIN_VERSION = "old"
    except ImportError:
        LANGCHAIN_AVAILABLE = False
        LANGCHAIN_VERSION = None
        # Create dummy classes for type hints
        class Document:
            def __init__(self, page_content, metadata=None):
                self.page_content = page_content
                self.metadata = metadata or {}
        class BaseRetriever:
            def get_relevant_documents(self, query):
                return []
        class PromptTemplate:
            def __init__(self, input_variables, template):
                self.input_variables = input_variables
                self.template = template
            def format(self, **kwargs):
                return self.template.format(**kwargs)

from app.services.rag_engine import FAISSEngine, RetrievalResult
from app.services.model_service import generate_response, is_model_available

logger = logging.getLogger(__name__)


class Stitch03LLM:
    """Custom LangChain LLM wrapper for Stitch03 model"""
    
    def __init__(self):
        self.model_name = "Stitch03/drug_interaction_model"
    
    def __call__(self, prompt: str, **kwargs) -> str:
        """Call the Stitch03 model"""
        if not is_model_available():
            logger.warning("Model not available, using fallback")
            return "I'm sorry, the model is not available."
        
        # Extract context and question from prompt
        # LangChain prompts usually have {context} and {question} placeholders
        response = generate_response("", prompt, max_length=256, temperature=0.7)
        return response if response else "I couldn't generate a response."
    
    def invoke(self, prompt: str, **kwargs) -> str:
        """LangChain v0.1+ interface"""
        return self.__call__(prompt, **kwargs)


class FAISSRetriever:
    """LangChain retriever that wraps our FAISS engine"""
    
    def __init__(self, faiss_engine: FAISSEngine, query_filter: Optional[callable] = None):
        self.faiss_engine = faiss_engine
        self.query_filter = query_filter
    
    def _get_relevant_documents(self, query: str) -> List[Document]:
        """Retrieve relevant documents for the query"""
        # Determine which indices to search based on query
        query_lower = query.lower()
        is_interaction = any(word in query_lower for word in ['interact', 'combination', 'together', 'with', 'between'])
        is_what_is = any(word in query_lower for word in ['what is', 'tell me about', 'describe', 'explain'])
        
        all_results = []
        
        if is_what_is:
            # Prioritize general drug info
            all_results.extend(self.faiss_engine.search(query, 'drug', k=3))
            all_results.extend(self.faiss_engine.search(query, 'ddi', k=1))
            all_results.extend(self.faiss_engine.search(query, 'food', k=1))
        elif is_interaction:
            # Prioritize interactions
            all_results.extend(self.faiss_engine.search(query, 'ddi', k=3))
            all_results.extend(self.faiss_engine.search(query, 'drug', k=1))
            all_results.extend(self.faiss_engine.search(query, 'food', k=1))
        else:
            # Search all indices
            all_results = self.faiss_engine.search_all_indices(query, k_per_index=2)
        
        # Filter results based on relevance to query
        if self.query_filter:
            all_results = [r for r in all_results if self.query_filter(query, r)]
        else:
            # Default filter: must contain at least one drug name from query
            filtered_results = self._filter_by_drug_names(query, all_results)
            all_results = filtered_results
        
        # Sort by score
        all_results.sort(key=lambda x: x.score, reverse=True)
        
        # Convert to LangChain Documents
        documents = []
        seen_texts = set()  # Avoid duplicates
        
        for result in all_results[:5]:  # Top 5 results
            if result.text not in seen_texts:
                seen_texts.add(result.text)
                doc = Document(
                    page_content=result.text,
                    metadata={
                        'source': result.source,
                        'score': result.score,
                        **result.metadata
                    }
                )
                documents.append(doc)
        
        return documents
    
    def _filter_by_drug_names(self, query: str, results: List[RetrievalResult]) -> List[RetrievalResult]:
        """Filter results to ensure they mention drugs from the query"""
        import re
        
        query_lower = query.lower()
        
        # Extract drug names from query
        known_drugs = ['aspirin', 'warfarin', 'metformin', 'ibuprofen', 'lisinopril', 
                      'lepirudin', 'apixaban', 'dabigatran', 'alcohol', 'acetaminophen',
                      'nsaid', 'nsaids', 'cetuximab', 'pozelimab', 'naproxen']
        
        # Special handling for "NSAIDs" queries - should match common NSAIDs
        if any(word in query_lower for word in ['nsaid', 'nsaids']):
            query_drugs.extend(['aspirin', 'ibuprofen', 'naproxen'])  # Common NSAIDs
        
        # Also look for capitalized words that might be drug names
        query_words = set(re.findall(r'\b[A-Z][a-z]+\b', query))
        query_drugs = []
        for word in query_words:
            word_lower = word.lower()
            if word_lower in known_drugs:
                query_drugs.append(word_lower)
        
        # Add lowercase drug mentions
        for drug in known_drugs:
            if drug in query_lower and drug not in query_drugs:
                query_drugs.append(drug)
        
        # If we found drugs in query, filter results
        if query_drugs:
            filtered = []
            for result in results:
                result_lower = result.text.lower()
                # Result must mention at least one drug from query
                if any(drug in result_lower for drug in query_drugs):
                    filtered.append(result)
                # Also allow if score is very high (might be relevant)
                elif result.score > 0.9:
                    filtered.append(result)
            
            return filtered if filtered else results  # Return filtered, or all if filtering removed everything
        
        return results  # No drugs found in query, return all results


class LangChainRAG:
    """LangChain-based RAG Pipeline"""
    
    def __init__(self, faiss_engine: FAISSEngine):
        self.faiss_engine = faiss_engine
        self.retriever = FAISSRetriever(faiss_engine)
        
        # Create LLM instance
        self.llm = Stitch03LLM() if is_model_available() else None
        
        # Create prompt template (works with both old and new LangChain)
        if LANGCHAIN_AVAILABLE:
            self.prompt_template = PromptTemplate(
                input_variables=["context", "question"],
                template="""You are Dr. Stitch, a medical AI assistant. Answer the question based ONLY on the provided context. 
If the context doesn't contain relevant information, say "I don't have sufficient information in my knowledge base."

IMPORTANT SAFETY RULES:
- Do NOT provide specific dosages
- Do NOT tell users to start, stop, or change medications
- Always recommend consulting healthcare professionals

Context:
{context}

Question: {question}

Answer:"""
            )
        else:
            # Fallback template class
            class SimpleTemplate:
                def __init__(self, template):
                    self.template = template
                def format(self, **kwargs):
                    return self.template.format(**kwargs)
            self.prompt_template = SimpleTemplate("""Context: {context}\n\nQuestion: {question}\n\nAnswer:""")
        
        logger.info("LangChain RAG initialized")
    
    def retrieve_and_generate(self, query: str, use_model: bool = True) -> Dict:
        """
        Retrieve relevant context and generate response
        
        Args:
            query: User query
            use_model: Whether to use the fine-tuned model (True) or templates (False)
        
        Returns:
            Dict with 'answer', 'context', 'source', 'confidence'
        """
        # Retrieve relevant documents
        documents = self.retriever.get_relevant_documents(query)
        
        if not documents:
            return {
                'answer': "I don't have sufficient information in my knowledge base to answer that question accurately.",
                'context': '',
                'source': 'None',
                'confidence': 0.0
            }
        
        # Combine context from documents
        context = "\n\n".join([doc.page_content for doc in documents])
        
        # Calculate confidence based on top result
        confidence = documents[0].metadata.get('score', 0.5) if documents else 0.0
        
        # Determine source
        source = documents[0].metadata.get('source', 'FAISS') if documents else 'None'
        
        # Generate answer
        if use_model and self.llm:
            try:
                # Format prompt with context and question
                prompt = self.prompt_template.format(context=context, question=query)
                answer = self.llm._call(prompt)
            except Exception as e:
                logger.error(f"Error generating with model: {str(e)}")
                # Fallback to template-based
                answer = self._generate_template_answer(context, query)
        else:
            answer = self._generate_template_answer(context, query)
        
        return {
            'answer': answer,
            'context': context,
            'source': source,
            'confidence': float(confidence)
        }
    
    def _generate_template_answer(self, context: str, query: str) -> str:
        """Fallback template-based answer generation"""
        if not context:
            return "I don't have sufficient information in my knowledge base."
        
        # Simple extraction - take first relevant sentence
        sentences = context.split('.')
        relevant_sentences = [s.strip() for s in sentences if s.strip()][:2]
        
        if relevant_sentences:
            return ". ".join(relevant_sentences) + "."
        
        return context[:200] + "..." if len(context) > 200 else context

