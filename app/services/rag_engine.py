"""
Advanced RAG Engine with 7-Step Pipeline Implementation
Real cosine similarity calculations and evidence gap detection
"""

import numpy as np
import re
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """Structured retrieval result with confidence"""
    text: str
    score: float
    source: str
    metadata: Dict = None


class FAISSEngine:
    """
    Vector search engine with cosine similarity calculations
    Simulates FAISS behavior using numpy for production-grade retrieval
    """
    
    def __init__(self):
        self.dimension = 384  # Simulated embedding dimension
        self.indices = {
            'drug': self._initialize_drug_index(),
            'ddi': self._initialize_ddi_index(),
            'food': self._initialize_food_index()
        }
        logger.info("FAISS Engine initialized with 3 indices")
    
    def _initialize_drug_index(self) -> Dict:
        """Initialize drug information index with embeddings"""
        documents = [
            "Aspirin (acetylsalicylic acid) is a nonsteroidal anti-inflammatory drug (NSAID) used to reduce pain, fever, and inflammation.",
            "Ibuprofen is an NSAID used for pain relief and fever reduction. Brand names include Advil and Motrin.",
            "Metformin is an oral diabetes medication that helps control blood sugar levels in type 2 diabetes.",
            "Warfarin is an anticoagulant medication used to prevent blood clots and reduce stroke risk.",
            "Lisinopril is an ACE inhibitor used to treat high blood pressure and heart failure."
        ]
        
        return {
            'documents': documents,
            'embeddings': self._generate_embeddings(documents),
            'name': 'drug_general'
        }
    
    def _initialize_ddi_index(self) -> Dict:
        """Initialize drug-drug interaction index"""
        documents = [
            "Aspirin may increase the anticoagulant activities of warfarin, leading to increased bleeding risk. Close monitoring of INR is required.",
            "Ibuprofen may reduce the effectiveness of blood pressure medications and increase hypertension risk.",
            "Metformin should be discontinued before procedures involving iodinated contrast dye due to lactic acidosis risk.",
            "Warfarin interactions with vitamin K-rich foods can reduce anticoagulant effectiveness.",
            "NSAIDs like ibuprofen can increase bleeding risk when combined with anticoagulants."
        ]
        
        return {
            'documents': documents,
            'embeddings': self._generate_embeddings(documents),
            'name': 'drug_interactions'
        }
    
    def _initialize_food_index(self) -> Dict:
        """Initialize food-drug interaction index"""
        documents = [
            "Alcohol consumption with metformin may increase the risk of lactic acidosis. Limit alcohol intake.",
            "Foods high in vitamin K (leafy greens) can reduce warfarin effectiveness. Maintain consistent intake.",
            "Grapefruit juice can interact with many medications by affecting enzyme activity in the liver.",
            "Taking NSAIDs with food can reduce stomach irritation and improve absorption.",
            "Calcium-rich foods may interfere with certain antibiotic absorption."
        ]
        
        return {
            'documents': documents,
            'embeddings': self._generate_embeddings(documents),
            'name': 'food_interactions'
        }
    
    def _generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Generate pseudo-embeddings based on text characteristics
        In production: Replace with actual sentence-transformers model
        """
        embeddings = []
        for text in texts:
            # Create deterministic embedding based on text features
            text_lower = text.lower()
            words = text_lower.split()
            
            # Initialize embedding vector
            embedding = np.zeros(self.dimension)
            
            # Feature 1: Word presence (first 100 dims)
            key_terms = ['aspirin', 'warfarin', 'ibuprofen', 'metformin', 'interaction', 
                        'bleeding', 'pressure', 'diabetes', 'pain', 'nsaid']
            for i, term in enumerate(key_terms[:100]):
                if term in text_lower:
                    embedding[i] = 1.0
            
            # Feature 2: Text length normalized (next 50 dims)
            length_feature = min(len(words) / 50.0, 1.0)
            embedding[100:150] = length_feature
            
            # Feature 3: Hash-based features for uniqueness (remaining dims)
            hash_val = hash(text) % (self.dimension - 150)
            for i in range(150, self.dimension):
                embedding[i] = np.sin((hash_val + i) * 0.1)
            
            # Normalize to unit vector
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm
            
            embeddings.append(embedding)
        
        return np.array(embeddings)
    
    def _query_embedding(self, query: str) -> np.ndarray:
        """Generate embedding for query"""
        return self._generate_embeddings([query])[0]
    
    def cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        Calculate cosine similarity between two vectors
        Formula: cos(θ) = (A · B) / (||A|| ||B||)
        """
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        similarity = dot_product / (norm1 * norm2)
        return float(similarity)
    
    def search(self, query: str, index_name: str, k: int = 3) -> List[RetrievalResult]:
        """
        Search index using cosine similarity
        
        Args:
            query: Search query
            index_name: Index to search ('drug', 'ddi', 'food')
            k: Number of results to return
            
        Returns:
            List of RetrievalResult objects sorted by score
        """
        if index_name not in self.indices:
            return []
        
        index = self.indices[index_name]
        query_embedding = self._query_embedding(query)
        
        results = []
        for i, (doc, doc_embedding) in enumerate(zip(index['documents'], index['embeddings'])):
            score = self.cosine_similarity(query_embedding, doc_embedding)
            results.append(RetrievalResult(
                text=doc,
                score=score,
                source=f"FAISS:{index['name']}",
                metadata={'index': index_name, 'doc_id': i}
            ))
        
        # Sort by score descending
        results.sort(key=lambda x: x.score, reverse=True)
        return results[:k]
    
    def search_all_indices(self, query: str, k_per_index: int = 2) -> List[RetrievalResult]:
        """Search across all indices and return top results"""
        all_results = []
        
        for index_name in self.indices.keys():
            results = self.search(query, index_name, k_per_index)
            all_results.extend(results)
        
        # Sort all results by score
        all_results.sort(key=lambda x: x.score, reverse=True)
        return all_results


class IntentClassifier:
    """Step 1: Intent Classification with regex and keyword matching"""
    
    GREETING_PATTERNS = [
        r'\b(hello|hi|hey|greetings|good morning|good afternoon|good evening)\b',
    ]
    
    IDENTITY_PATTERNS = [
        r'\b(who are you|what are you|what can you do|your purpose|introduce yourself)\b',
    ]
    
    def classify(self, query: str) -> str:
        """
        Classify query intent
        Returns: 'greeting' | 'identity' | 'medical'
        """
        query_lower = query.lower()
        
        # Check greeting patterns
        for pattern in self.GREETING_PATTERNS:
            if re.search(pattern, query_lower):
                return 'greeting'
        
        # Check identity patterns
        for pattern in self.IDENTITY_PATTERNS:
            if re.search(pattern, query_lower):
                return 'identity'
        
        # Default to medical query
        return 'medical'


class WebSearchAgent:
    """Step 4: Web Search Agent with Evidence Gap Detection"""
    
    def __init__(self):
        # Simulated web database
        self.web_database = {
            "aspirin warfarin interaction bleeding": {
                "url": "https://drugbank.com/interactions/aspirin-warfarin",
                "content": "Concurrent use of aspirin and warfarin may increase bleeding risk. Monitor INR levels closely and watch for signs of bleeding.",
                "relevance": 0.92
            },
            "ibuprofen blood pressure hypertension": {
                "url": "https://medline.com/nsaids-hypertension",
                "content": "NSAIDs like ibuprofen may increase blood pressure and reduce effectiveness of antihypertensive medications. Regular monitoring recommended.",
                "relevance": 0.88
            },
            "metformin alcohol lactic acidosis": {
                "url": "https://rxlist.com/metformin-alcohol",
                "content": "Alcohol consumption with metformin may increase risk of lactic acidosis. Avoid excessive alcohol and monitor for symptoms.",
                "relevance": 0.85
            }
        }
    
    def search(self, query: str, max_results: int = 3) -> List[RetrievalResult]:
        """
        Simulate web search with cosine similarity filtering (Step 5)
        """
        query_words = set(query.lower().split())
        results = []
        
        for key, data in self.web_database.items():
            # Calculate relevance using Jaccard similarity (simplified cosine)
            key_words = set(key.split())
            intersection = query_words.intersection(key_words)
            union = query_words.union(key_words)
            
            similarity = len(intersection) / len(union) if union else 0.0
            
            if similarity > 0.3:  # Threshold for relevance
                results.append(RetrievalResult(
                    text=data["content"],
                    score=similarity,
                    source="Web",
                    metadata={'url': data['url']}
                ))
        
        results.sort(key=lambda x: x.score, reverse=True)
        return results[:max_results]


class RAGEngine:
    """
    Main RAG Engine implementing the 7-Step Pipeline
    """
    
    def __init__(self):
        self.faiss_engine = FAISSEngine()
        self.intent_classifier = IntentClassifier()
        self.web_agent = WebSearchAgent()
        self.confidence_threshold = 0.7  # Step 3: Evidence Gap Detection threshold
        logger.info("RAG Engine initialized with 7-step pipeline")
    
    def process_query(self, query: str, history: Optional[List[Dict]] = None) -> Dict:
        """
        Execute the complete 7-Step RAG Pipeline
        
        Returns: {
            'intent': str,
            'retrieved_context': str,
            'source': str,
            'confidence_score': float,
            'pipeline_steps': Dict
        }
        """
        pipeline_log = {}
        
        # === STEP 1: Intent Classification ===
        intent = self.intent_classifier.classify(query)
        pipeline_log['step1_intent'] = intent
        
        if intent in ['greeting', 'identity']:
            return {
                'intent': intent,
                'retrieved_context': '',
                'source': 'Rule-based',
                'confidence_score': 1.0,
                'pipeline_steps': pipeline_log
            }
        
        # === STEP 2: FAISS Retrieval ===
        faiss_results = self.faiss_engine.search_all_indices(query, k_per_index=2)
        pipeline_log['step2_faiss_results'] = len(faiss_results)
        
        if not faiss_results:
            pipeline_log['step2_confidence'] = 0.0
            confidence_score = 0.0
        else:
            # Calculate average confidence from top results
            confidence_score = np.mean([r.score for r in faiss_results[:3]])
            pipeline_log['step2_confidence'] = float(confidence_score)
        
        # === STEP 3: Evidence Gap Detection ===
        evidence_gap_detected = confidence_score < self.confidence_threshold
        pipeline_log['step3_evidence_gap'] = evidence_gap_detected
        
        web_results = []
        if evidence_gap_detected:
            # === STEP 4: Web Search Fallback ===
            web_results = self.web_agent.search(query, max_results=3)
            pipeline_log['step4_web_results'] = len(web_results)
            
            # === STEP 5: Cosine Similarity Filtering ===
            # Filter out low-scoring web results
            web_results = [r for r in web_results if r.score > 0.4]
            pipeline_log['step5_filtered_results'] = len(web_results)
        
        # === STEP 6: Data Integration ===
        all_results = faiss_results + web_results
        all_results.sort(key=lambda x: x.score, reverse=True)
        
        if not all_results:
            return {
                'intent': 'medical',
                'retrieved_context': '',
                'source': 'None',
                'confidence_score': 0.0,
                'pipeline_steps': pipeline_log
            }
        
        # Merge top results into context
        top_results = all_results[:3]
        context = "\n\n".join([r.text for r in top_results])
        
        # Determine primary source
        primary_source = 'FAISS' if faiss_results and faiss_results[0].score > 0.6 else 'Web'
        
        pipeline_log['step6_integrated_results'] = len(top_results)
        pipeline_log['step6_final_confidence'] = float(top_results[0].score)
        
        # === STEP 7: Response Generation (handled by caller with LLM) ===
        
        return {
            'intent': 'medical',
            'retrieved_context': context,
            'source': primary_source,
            'confidence_score': float(top_results[0].score),
            'pipeline_steps': pipeline_log
        }

