"""
RAG Pipeline Module: Retrieval-Augmented Generation Logic
Following SOLID principles with mock implementations
"""

from typing import List, Dict, Tuple, Optional
from abc import ABC, abstractmethod
import re
import random


# ============================================================================
# Abstract Interfaces (Interface Segregation & Dependency Inversion)
# ============================================================================

class VectorStore(ABC):
    """Abstract interface for vector stores (FAISS, etc.)"""
    
    @abstractmethod
    def search(self, query: str, k: int = 5) -> List[Dict]:
        """Search for relevant documents"""
        pass


class SearchAgent(ABC):
    """Abstract interface for search agents"""
    
    @abstractmethod
    def search(self, query: str, max_results: int = 5) -> List[Dict]:
        """Perform search and return results"""
        pass


class LLMGenerator(ABC):
    """Abstract interface for LLM generation"""
    
    @abstractmethod
    def generate(self, prompt: str, max_length: int = 512) -> str:
        """Generate response from prompt"""
        pass


# ============================================================================
# Mock Implementations (Liskov Substitution - can be replaced with real ones)
# ============================================================================

class MockFAISSIndex(VectorStore):
    """
    Mock FAISS index that simulates semantic search
    In production: Replace with actual FAISS + SentenceTransformer
    """
    
    def __init__(self, index_name: str, mock_data: Dict[str, str]):
        self.index_name = index_name
        self.mock_data = mock_data
    
    def search(self, query: str, k: int = 5) -> List[Dict]:
        """Simulate FAISS search using keyword matching"""
        query_lower = query.lower()
        results = []
        
        for key, value in self.mock_data.items():
            # Simple keyword matching simulation
            if any(keyword in query_lower for keyword in key.split()):
                # Simulate confidence score
                score = random.uniform(0.7, 0.95)
                results.append({
                    "text": value,
                    "score": score,
                    "source": self.index_name
                })
        
        # Sort by score and return top k
        results.sort(key=lambda x: x['score'], reverse=True)
        return results[:k]


class MockWebSearchAgent(SearchAgent):
    """
    Mock Web Search Agent with cosine similarity filtering
    In production: Replace with actual web scraping + reranking
    """
    
    def __init__(self):
        # Simulated web results database
        self.web_database = {
            "aspirin warfarin": {
                "url": "https://drugbank.com/interactions/aspirin-warfarin",
                "snippet": "Concurrent use of aspirin and warfarin may increase bleeding risk. Monitor INR levels closely.",
                "relevance": 0.92
            },
            "ibuprofen blood pressure": {
                "url": "https://medline.com/nsaids-hypertension",
                "snippet": "NSAIDs like ibuprofen may increase blood pressure and reduce effectiveness of antihypertensive medications.",
                "relevance": 0.88
            },
            "metformin alcohol": {
                "url": "https://rxlist.com/metformin-alcohol",
                "snippet": "Alcohol consumption with metformin may increase risk of lactic acidosis. Avoid excessive alcohol.",
                "relevance": 0.85
            }
        }
    
    def search(self, query: str, max_results: int = 5) -> List[Dict]:
        """Simulate web search with cosine similarity filtering"""
        query_lower = query.lower()
        results = []
        
        for key, data in self.web_database.items():
            # Simulate cosine similarity
            similarity = self._calculate_similarity(query_lower, key)
            
            if similarity > 0.5:  # Threshold for relevance
                results.append({
                    "text": data["snippet"],
                    "url": data["url"],
                    "score": similarity,
                    "source": "Web"
                })
        
        # Sort by similarity score
        results.sort(key=lambda x: x['score'], reverse=True)
        return results[:max_results]
    
    def _calculate_similarity(self, query: str, key: str) -> float:
        """Mock cosine similarity calculation using keyword overlap"""
        query_words = set(query.split())
        key_words = set(key.split())
        
        if not query_words or not key_words:
            return 0.0
        
        intersection = query_words.intersection(key_words)
        union = query_words.union(key_words)
        
        # Jaccard similarity as a proxy for cosine
        return len(intersection) / len(union) if union else 0.0


class MockLLMGenerator(LLMGenerator):
    """
    Mock LLM Generator (simulates the fine-tuned model)
    In production: Replace with actual model (Qwen2.5-0.5B-Instruct fine-tuned)
    """
    
    def generate(self, prompt: str, max_length: int = 512) -> str:
        """
        Simulate LLM generation by extracting context from prompt
        In production: Use actual transformers pipeline
        """
        # Extract context from prompt
        context_match = re.search(r'\*\*Provided Context:\*\*\n(.*?)\n\*\*', prompt, re.DOTALL)
        query_match = re.search(r'\*\*Current User Query:\*\*\n(.*?)\n\*\*', prompt, re.DOTALL)
        
        if context_match and query_match:
            context = context_match.group(1).strip()
            query = query_match.group(1).strip()
            
            # Simple template-based response generation
            if context and context != "No relevant information found.":
                response = f"Based on the available medical information, {context.lower()}"
            else:
                response = "I don't have sufficient information in my knowledge base to answer that question accurately."
        else:
            response = "I apologize, but I couldn't process that query properly."
        
        return response


# ============================================================================
# RAG Pipeline (Single Responsibility - orchestrates the RAG flow)
# ============================================================================

class IntentClassifier:
    """Classifies user query intent"""
    
    GREETING_PATTERNS = [
        r'\b(hello|hi|hey|greetings)\b',
        r'\b(good morning|good afternoon|good evening)\b'
    ]
    
    IDENTITY_PATTERNS = [
        r'\b(who are you|what are you|what can you do)\b',
        r'\b(what is your name|introduce yourself)\b',
        r'\b(your purpose|your function)\b'
    ]
    
    def classify(self, query: str) -> str:
        """
        Classify query into: Greeting, Identity, or Medical
        Returns: "greeting" | "identity" | "medical"
        """
        query_lower = query.lower()
        
        # Check greeting patterns
        for pattern in self.GREETING_PATTERNS:
            if re.search(pattern, query_lower):
                return "greeting"
        
        # Check identity patterns
        for pattern in self.IDENTITY_PATTERNS:
            if re.search(pattern, query_lower):
                return "identity"
        
        # Default to medical query
        return "medical"


class RAGPipeline:
    """
    Main RAG Pipeline orchestrator
    Following Dependency Inversion - depends on abstractions
    """
    
    def __init__(
        self,
        drug_index: VectorStore,
        ddi_index: VectorStore,
        food_index: VectorStore,
        web_agent: SearchAgent,
        llm_generator: LLMGenerator
    ):
        self.drug_index = drug_index
        self.ddi_index = ddi_index
        self.food_index = food_index
        self.web_agent = web_agent
        self.llm_generator = llm_generator
        self.intent_classifier = IntentClassifier()
        
        # Evidence gap detection threshold
        self.confidence_threshold = 0.7
    
    def retrieve_context(self, query: str) -> Tuple[str, str]:
        """
        Retrieve context from multiple FAISS indices
        Returns: (context_text, source)
        """
        all_results = []
        
        # Search all three indices
        all_results.extend(self.drug_index.search(query, k=3))
        all_results.extend(self.ddi_index.search(query, k=3))
        all_results.extend(self.food_index.search(query, k=3))
        
        if not all_results:
            return "", "None"
        
        # Sort by confidence score
        all_results.sort(key=lambda x: x['score'], reverse=True)
        
        # Get best result
        best_result = all_results[0]
        
        # Evidence gap detection
        if best_result['score'] < self.confidence_threshold:
            return "", "Low_Confidence"
        
        # Combine top results
        context = "\n".join([r['text'] for r in all_results[:3]])
        return context, "FAISS"
    
    def web_search_fallback(self, query: str) -> Tuple[str, str]:
        """
        Web search fallback when FAISS context is insufficient
        Returns: (context_text, source)
        """
        web_results = self.web_agent.search(query, max_results=3)
        
        if not web_results:
            return "No relevant information found.", "None"
        
        # Combine top web results
        context = "\n".join([
            f"[Source: {r['url']}] {r['text']}" 
            for r in web_results
        ])
        
        return context, "Web"
    
    def process_query(
        self, 
        query: str, 
        history: Optional[List[Dict]] = None
    ) -> Dict:
        """
        Main pipeline execution
        Returns: {response, source, context, intent}
        """
        # Step 1: Intent Classification
        intent = self.intent_classifier.classify(query)
        
        if intent in ["greeting", "identity"]:
            # Non-medical queries handled separately
            return {
                "response": f"Intent detected: {intent}",
                "source": "Rule-based",
                "context": "",
                "intent": intent
            }
        
        # Step 2: Context Retrieval (RAG Layer)
        context, source = self.retrieve_context(query)
        
        # Step 3: Web Search Fallback (if needed)
        if source in ["None", "Low_Confidence"]:
            context, source = self.web_search_fallback(query)
        
        # Step 4: LLM Generation (will be handled by Flask app with safety)
        return {
            "response": "",  # To be filled by LLM
            "source": source,
            "context": context,
            "intent": intent
        }


# ============================================================================
# Factory Pattern for easy instantiation (Open/Closed Principle)
# ============================================================================

class RAGPipelineFactory:
    """Factory to create RAG pipeline with mock data"""
    
    @staticmethod
    def create_mock_pipeline() -> RAGPipeline:
        """Create a RAG pipeline with mock implementations"""
        
        # Mock data for drug index
        drug_mock_data = {
            "aspirin acetylsalicylic": "Aspirin (acetylsalicylic acid) is a nonsteroidal anti-inflammatory drug (NSAID) used to reduce pain, fever, and inflammation.",
            "ibuprofen advil": "Ibuprofen is an NSAID used for pain relief and fever reduction. Brand names include Advil and Motrin.",
            "metformin diabetes": "Metformin is an oral diabetes medication that helps control blood sugar levels in type 2 diabetes."
        }
        
        # Mock data for DDI index
        ddi_mock_data = {
            "aspirin warfarin anticoagulant": "Aspirin may increase the anticoagulant activities of warfarin, leading to increased bleeding risk.",
            "ibuprofen blood pressure": "Ibuprofen may reduce the effectiveness of blood pressure medications and increase hypertension risk.",
            "metformin contrast dye": "Metformin should be discontinued before procedures involving iodinated contrast dye due to lactic acidosis risk."
        }
        
        # Mock data for food interaction index
        food_mock_data = {
            "metformin alcohol": "Alcohol consumption with metformin may increase the risk of lactic acidosis. Limit alcohol intake.",
            "warfarin vitamin k": "Foods high in vitamin K (leafy greens) can reduce warfarin effectiveness. Maintain consistent intake.",
            "grapefruit medications": "Grapefruit juice can interact with many medications by affecting enzyme activity in the liver."
        }
        
        # Create mock components
        drug_index = MockFAISSIndex("drug_general", drug_mock_data)
        ddi_index = MockFAISSIndex("drug_interactions", ddi_mock_data)
        food_index = MockFAISSIndex("food_interactions", food_mock_data)
        web_agent = MockWebSearchAgent()
        llm_generator = MockLLMGenerator()
        
        return RAGPipeline(
            drug_index=drug_index,
            ddi_index=ddi_index,
            food_index=food_index,
            web_agent=web_agent,
            llm_generator=llm_generator
        )


# Testing
if __name__ == "__main__":
    # Create pipeline
    pipeline = RAGPipelineFactory.create_mock_pipeline()
    
    # Test queries
    test_queries = [
        "Hello!",
        "What are you?",
        "What is the interaction between aspirin and warfarin?",
        "Can I take metformin with alcohol?"
    ]
    
    for query in test_queries:
        print(f"\nQuery: {query}")
        result = pipeline.process_query(query)
        print(f"Intent: {result['intent']}")
        print(f"Source: {result['source']}")
        print(f"Context: {result['context'][:100]}..." if result['context'] else "Context: None")
        print("-" * 80)

