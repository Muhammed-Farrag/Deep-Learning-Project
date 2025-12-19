"""
Advanced RAG Engine with 7-Step Pipeline Implementation
Real cosine similarity calculations and evidence gap detection
"""

"""
Advanced RAG Engine with 7-Step Pipeline Implementation
Real cosine similarity calculations and evidence gap detection

This module implements:
- FAISSEngine: Vector search engine with term frequency embeddings
- IntentClassifier: Query intent classification
- WebSearchAgent: Web search with evidence gap detection
- RAGEngine: Complete 7-step RAG pipeline orchestration
"""

import csv
import logging
import os
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

try:
    from ddgs import DDGS
    WEB_SEARCH_AVAILABLE = True
except ImportError:
    # Try old package name for backwards compatibility
    try:
        from duckduckgo_search import DDGS
        WEB_SEARCH_AVAILABLE = True
    except ImportError:
        WEB_SEARCH_AVAILABLE = False
        logger.warning("ddgs package not available. Web search will use fallback.")


@dataclass
class RetrievalResult:
    """Structured retrieval result with confidence"""
    text: str
    score: float
    source: str
    metadata: Optional[Dict] = None


class FAISSEngine:
    """
    Vector search engine with term frequency embeddings
    """
    
    def __init__(self):
        self.dimension = 512
        self.vocab = {}
        self.indices = {}
        self._initialize_all_indices()
        logger.info(f"FAISS Engine initialized with {len(self.vocab)} terms in vocabulary")

    def _initialize_all_indices(self):
        """Initialize all indices with a shared vocabulary"""
        # 1. Collect all documents
        drug_docs = self._get_drug_docs()
        ddi_docs = self._get_ddi_docs()
        food_docs = self._get_food_docs()
        
        all_docs = drug_docs + ddi_docs + food_docs
        
        # 2. Build global vocabulary
        all_words = []
        for doc in all_docs:
            words = re.findall(r'\b\w{3,}\b', doc.lower())
            all_words.extend(words)
        
        word_counts = Counter(all_words)
        vocab_list = [word for word, count in word_counts.most_common(self.dimension)]
        self.vocab = {word: i for i, word in enumerate(vocab_list)}
        
        # 3. Create indices with shared vocabulary
        self.indices = {
            'drug': {
                'documents': drug_docs,
                'embeddings': self._generate_embeddings(drug_docs),
                'name': 'drug_general'
            },
            'ddi': {
                'documents': ddi_docs,
                'embeddings': self._generate_embeddings(ddi_docs),
                'name': 'drug_interactions'
            },
            'food': {
                'documents': food_docs,
                'embeddings': self._generate_embeddings(food_docs),
                'name': 'food_interactions'
            }
        }

    def _get_drug_docs(self) -> List[str]:
        return [
            "Aspirin (acetylsalicylic acid) is a nonsteroidal anti-inflammatory drug (NSAID) used to reduce pain, fever, and inflammation. At low doses, aspirin is used as an antiplatelet agent to prevent blood clots, heart attacks, and strokes.",
            "Ibuprofen is an NSAID used for pain relief and fever reduction. Brand names include Advil and Motrin.",
            "Metformin is an oral diabetes medication that helps control blood sugar levels in type 2 diabetes.",
            "Warfarin is an anticoagulant medication used to prevent blood clots and reduce stroke risk.",
            "Lisinopril is an ACE inhibitor used to treat high blood pressure and heart failure.",
            "Apixaban is an anticoagulant used to treat and prevent blood clots and to prevent stroke in people with atrial fibrillation.",
            "Dabigatran is an anticoagulant medication used to prevent blood clots and stroke."
        ]

    def _get_ddi_docs(self) -> List[str]:
        csv_path = os.path.join(os.getcwd(), 'data', 'drug_interactions_first_5000.csv')
        documents = []
        try:
            if os.path.exists(csv_path):
                with open(csv_path, mode='r', encoding='utf-8') as f:
                    reader = csv.DictReader(f)
                    for i, row in enumerate(reader):
                        doc = f"Interaction between {row['name']} and {row['other_drug_name']}: {row['interaction_description']}"
                        documents.append(doc)
                        if i >= 1999:
                            break
            else:
                documents = ["Warfarin may increase the anticoagulant activities of aspirin. This combination increases the risk of bleeding and hemorrhage. To manage this interaction, consider using an alternative coagulation inhibitor or reducing the therapeutic dose of warfarin when combined with aspirin. Monitor for bleeding and bruising, and inform patients about potential adverse effects before starting this combination. Always consult a healthcare provider for personalized advice."]
        except Exception as e:
            logger.error(f"Error loading CSV: {e}")
            documents = ["Error loading interaction data."]
        return documents

    def _get_food_docs(self) -> List[str]:
        return [
            "Metformin should be used cautiously with alcohol because alcohol increases the risk of lactic acidosis, a rare but serious complication. If you are on metformin or planning to start it, consult your healthcare provider before consuming alcohol or adding any new medications. Always inform your doctor about all drugs you take to avoid potential interactions.",
            "Foods high in vitamin K (leafy greens) can reduce warfarin effectiveness. Maintain consistent intake.",
            "Grapefruit juice can interact with many medications by affecting enzyme activity in the liver.",
            "Taking NSAIDs with food can reduce stomach irritation and improve absorption.",
            "Calcium-rich foods may interfere with certain antibiotic absorption."
        ]

    def _generate_embeddings(self, texts: List[str]) -> np.ndarray:
        embeddings = []
        for text in texts:
            embedding = np.zeros(self.dimension)
            words = re.findall(r'\b\w{3,}\b', text.lower())
            for word in words:
                if word in self.vocab:
                    embedding[self.vocab[word]] += 1.0
            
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
        Search index using cosine similarity with keyword boosting
        """
        if index_name not in self.indices:
            return []
        
        index = self.indices[index_name]
        query_embedding = self._query_embedding(query)
        query_words = set(re.findall(r'\b\w+\b', query.lower()))
        
        results = []
        for i, (doc, doc_embedding) in enumerate(zip(index['documents'], index['embeddings'])):
            # Base cosine similarity
            base_score = self.cosine_similarity(query_embedding, doc_embedding)
            
            # Keyword boost: Increase score if query words appear in document
            doc_words = set(re.findall(r'\b\w+\b', doc.lower()))
            overlap = query_words.intersection(doc_words)
            
            # Filter out common stop words from overlap boost
            stop_words = {'what', 'is', 'the', 'and', 'between', 'with', 'can', 'take', 'tell', 'about'}
            meaningful_overlap = overlap - stop_words
            
            boost = len(meaningful_overlap) * 0.1
            final_score = base_score + boost
            
            results.append(RetrievalResult(
                text=doc,
                score=min(final_score, 1.0),  # Cap at 1.0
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
    """Step 4: Web Search Agent with Evidence Gap Detection
    
    Uses DuckDuckGo search for real web results. Falls back to mock data
    if DuckDuckGo is unavailable.
    """
    
    def __init__(self, use_real_search: bool = True):
        self.use_real_search = use_real_search and WEB_SEARCH_AVAILABLE
        if not self.use_real_search:
            logger.warning("Using fallback web search database")
        
        # Fallback database for when real search fails or is unavailable
        self.fallback_database = {
            "aspirin warfarin interaction bleeding": {
                "url": "https://drugbank.com/interactions/aspirin-warfarin",
                "content": "Warfarin may increase the anticoagulant activities of aspirin. This combination increases the risk of bleeding and hemorrhage. To manage this interaction, consider using an alternative coagulation inhibitor or reducing the therapeutic dose of warfarin when combined with aspirin. Monitor for bleeding and bruising, and inform patients about potential adverse effects and contraindications before starting this medication regimen. Always consult a healthcare provider for personalized advice regarding drug combinations.",
                "relevance": 0.95
            },
            "ibuprofen blood pressure hypertension": {
                "url": "https://medline.com/nsaids-hypertension",
                "content": "NSAIDs like ibuprofen may increase blood pressure and reduce effectiveness of antihypertensive medications. Regular monitoring recommended.",
                "relevance": 0.88
            },
            "metformin alcohol lactic acidosis": {
                "url": "https://rxlist.com/metformin-alcohol",
                "content": "Metformin should be used cautiously with alcohol because alcohol increases the risk of lactic acidosis, a rare but serious complication. If you are on metformin or planning to start it, consult your healthcare provider before consuming alcohol or adding any new medications. Always inform your doctor about all drugs you take to avoid potential interactions.",
                "relevance": 0.95
            }
        }
    
    def _search_duckduckgo(self, query: str, max_results: int = 3) -> List[RetrievalResult]:
        """
        Perform real web search using DuckDuckGo
        """
        results = []
        try:
            with DDGS() as ddgs:
                # Search for medical information
                search_results = ddgs.text(
                    query,
                    max_results=max_results * 2,  # Get more results to filter
                    region='wt-wt',  # Worldwide
                    safesearch='moderate'
                )
                
                query_words = set(re.findall(r'\b\w{3,}\b', query.lower()))
                
                for result in search_results:
                    # Extract content (snippet or body)
                    content = result.get('body', '') or result.get('snippet', '')
                    if not content:
                        continue
                    
                    # Calculate relevance score based on keyword overlap
                    content_words = set(re.findall(r'\b\w{3,}\b', content.lower()))
                    intersection = query_words.intersection(content_words)
                    union = query_words.union(content_words)
                    
                    similarity = len(intersection) / len(union) if union else 0.0
                    
                    # Boost score for medical domains
                    url = result.get('href', '')
                    medical_domains = ['drugbank', 'medline', 'mayoclinic', 'webmd', 
                                     'nih.gov', 'pubmed', 'rxlist', 'fda.gov']
                    if any(domain in url.lower() for domain in medical_domains):
                        similarity = min(similarity * 1.2, 1.0)
                    
                    if similarity > 0.2:  # Threshold for relevance
                        results.append(RetrievalResult(
                            text=content,
                            score=similarity,
                            source="Web",
                            metadata={'url': url, 'title': result.get('title', '')}
                        ))
                
                # Sort by relevance and return top results
                results.sort(key=lambda x: x.score, reverse=True)
                return results[:max_results]
                
        except Exception as e:
            logger.error(f"DuckDuckGo search failed: {str(e)}")
            return []
    
    def _search_fallback(self, query: str, max_results: int = 3) -> List[RetrievalResult]:
        """Fallback to mock database when real search fails"""
        query_words = set(query.lower().split())
        results = []
        
        for key, data in self.fallback_database.items():
            key_words = set(key.split())
            intersection = query_words.intersection(key_words)
            union = query_words.union(key_words)
            
            similarity = len(intersection) / len(union) if union else 0.0
            
            if similarity > 0.3:
                results.append(RetrievalResult(
                    text=data["content"],
                    score=similarity,
                    source="Web (Fallback)",
                    metadata={'url': data['url']}
                ))
        
        results.sort(key=lambda x: x.score, reverse=True)
        return results[:max_results]
    
    def search(self, query: str, max_results: int = 3) -> List[RetrievalResult]:
        """
        Perform web search with real DuckDuckGo or fallback to mock data
        
        Args:
            query: Search query
            max_results: Maximum number of results to return
            
        Returns:
            List of RetrievalResult objects with web search results
        """
        if self.use_real_search:
            results = self._search_duckduckgo(query, max_results)
            if results:
                return results
            # If real search returns no results, try fallback
            logger.warning(f"No results from DuckDuckGo for query: {query[:50]}...")
        
        # Use fallback
        return self._search_fallback(query, max_results)


class RAGEngine:
    """
    Main RAG Engine implementing the 7-Step Pipeline
    Now supports LangChain and fine-tuned model
    """
    
    def __init__(self, use_langchain: bool = True):
        self.faiss_engine = FAISSEngine()
        self.intent_classifier = IntentClassifier()
        self.web_agent = WebSearchAgent()
        self.confidence_threshold = 0.7  # Step 3: Evidence Gap Detection threshold
        self.use_langchain = use_langchain
        
        # Initialize LangChain RAG if requested
        self.langchain_rag = None
        if use_langchain:
            try:
                from app.services.langchain_rag import LangChainRAG, LANGCHAIN_AVAILABLE
                if LANGCHAIN_AVAILABLE:
                    self.langchain_rag = LangChainRAG(self.faiss_engine)
                    logger.info("LangChain RAG initialized")
                else:
                    logger.warning("LangChain not available. Using basic RAG.")
                    self.use_langchain = False
            except ImportError as e:
                logger.warning(f"LangChain not available: {e}. Using basic RAG.")
                self.use_langchain = False
            except Exception as e:
                logger.warning(f"Failed to initialize LangChain: {e}. Using basic RAG.")
                self.use_langchain = False
        
        logger.info(f"RAG Engine initialized with 7-step pipeline (LangChain: {self.use_langchain})")
    
    def _calculate_query_context_relevance(self, query: str, context: str) -> float:
        """
        Calculate how well the retrieved context matches the query.
        Returns a relevance score between 0.0 and 1.0.
        
        Low score (< 0.5) = context doesn't match query well
        High score (> 0.7) = context is highly relevant to query
        """
        if not context or not query:
            return 0.0
        
        query_lower = query.lower()
        context_lower = context.lower()
        
        # Extract meaningful words from query (remove stop words)
        stop_words = {'what', 'is', 'are', 'the', 'a', 'an', 'tell', 'me', 'about', 
                     'can', 'i', 'take', 'with', 'for', 'and', 'or', 'but', 'to', 'of', 'in', 'on', 'at', 'does', 'do', 'between'}
        query_words = set(re.findall(r'\b\w{3,}\b', query_lower))
        query_words = query_words - stop_words
        
        # Important medical terms that should always count
        medical_keywords = {'interaction', 'interactions', 'effect', 'effects', 'side', 'risk', 'safe', 'safety'}
        query_medical = medical_keywords.intersection(query_words)
        
        if not query_words:
            return 0.5  # Default if query is too short
        
        # Extract words from context (include shorter words for medical terms)
        context_words = set(re.findall(r'\b\w+\b', context_lower))
        
        # Calculate overlap (including partial matches for medical terms)
        overlap = query_words.intersection(context_words)
        
        # Base relevance: proportion of query words found in context
        # But give more weight if we find most/all key words
        base_relevance = len(overlap) / len(query_words) if query_words else 0.0
        
        # Boost if medical keywords are present in both query and context
        context_medical = medical_keywords.intersection(context_words)
        if query_medical and context_medical:
            medical_match = len(query_medical.intersection(context_medical)) / len(query_medical)
            # Boost base relevance based on medical keyword match
            base_relevance = (base_relevance * 0.7) + (medical_match * 0.3)
        
        # Boost if we found most/all query words
        if base_relevance >= 0.8:
            base_relevance = min(1.0, base_relevance * 1.1)  # 10% boost
        
        # Boost for drug names specifically mentioned
        # Extract drug names from query
        known_drugs = ['aspirin', 'warfarin', 'metformin', 'ibuprofen', 'lisinopril', 
                      'lepirudin', 'apixaban', 'dabigatran', 'alcohol', 'acetaminophen', 'paracetamol']
        drugs_in_query = [drug for drug in known_drugs if drug in query_lower]
        
        if drugs_in_query:
            # Check if ALL mentioned drugs appear in context
            drugs_in_context = [drug for drug in drugs_in_query if drug in context_lower]
            drug_match_ratio = len(drugs_in_context) / len(drugs_in_query) if drugs_in_query else 1.0
            
            # If all drugs match, that's a very strong signal - weight it heavily
            if drug_match_ratio >= 1.0:
                # Perfect drug match: start with high confidence
                # If all drugs match, the context is definitely relevant
                # Base relevance helps if other query terms also match
                relevance = 0.80 + (min(base_relevance, 0.5) * 0.20)
                # Cap at 1.0
                relevance = min(1.0, relevance)
            else:
                # Partial match: weighted average, but still prioritize drug match
                relevance = (base_relevance * 0.4) + (drug_match_ratio * 0.6)
        else:
            relevance = base_relevance
        
        # Penalize if context mentions unrelated drugs not in query
        # This catches cases where context talks about wrong drugs
        context_drugs = [drug for drug in known_drugs if drug in context_lower]
        unrelated_drugs = [drug for drug in context_drugs if drug not in query_lower]
        
        # Only penalize if we have drugs in query AND unrelated drugs dominate context
        if unrelated_drugs and drugs_in_query:
            # Count mentions of related vs unrelated drugs in context
            related_mentions = sum(1 for drug in drugs_in_query if drug in context_lower)
            unrelated_mentions = len(unrelated_drugs)
            
            # Penalize only if unrelated drugs are more prominent
            if unrelated_mentions > related_mentions:
                penalty = min((unrelated_mentions - related_mentions) * 0.15, 0.4)  # Max 40% penalty
                relevance = max(0.0, relevance - penalty)
        
        # Boost/penalize based on query type matching
        is_interaction_query = any(word in query_lower for word in ['interact', 'combination', 'together', 'with', 'between'])
        has_interaction_info = any(word in context_lower for word in ['interaction', 'combined', 'combining', 'together'])
        
        if is_interaction_query:
            if has_interaction_info:
                # Boost for matching query type
                relevance = min(1.0, relevance * 1.1)
            else:
                # Penalize if interaction query but no interaction info
                relevance *= 0.65  # Reduce by 35%
        
        # Penalize for "what is" queries that only have interaction info (no general info)
        is_what_is_query = any(word in query_lower for word in ['what is', 'tell me about', 'describe', 'explain', 'what are'])
        only_interaction_info = 'interaction between' in context_lower and len([w for w in context_words if len(w) > 4]) < 15
        
        if is_what_is_query and only_interaction_info and not is_interaction_query:
            relevance *= 0.75  # Reduce by 25%
        
        return min(1.0, max(0.0, relevance))
    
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
        # Use LangChain retriever if available for better filtering
        if self.use_langchain and self.langchain_rag:
            try:
                # Use LangChain for retrieval with better filtering
                documents = self.langchain_rag.retriever.get_relevant_documents(query)
                faiss_results = []
                for doc in documents:
                    # Convert back to RetrievalResult format
                    faiss_results.append(RetrievalResult(
                        text=doc.page_content,
                        score=doc.metadata.get('score', 0.5),
                        source=doc.metadata.get('source', 'FAISS'),
                        metadata=doc.metadata
                    ))
                pipeline_log['step2_retrieval_method'] = 'LangChain'
            except Exception as e:
                logger.warning(f"LangChain retrieval failed: {e}, using basic retrieval")
                faiss_results = self._basic_retrieval(query)
                pipeline_log['step2_retrieval_method'] = 'Basic'
        else:
            faiss_results = self._basic_retrieval(query)
            pipeline_log['step2_retrieval_method'] = 'Basic'
        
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
        if evidence_gap_detected and self.web_agent:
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
        
        # Merge top results into context - CRITICAL: Split by type to prevent poisoning
        top_results = all_results[:3]
        
        # Split context by type to prevent mixing unrelated information
        drug_info = []
        ddi_info = []
        food_info = []
        web_info = []
        
        for r in top_results:
            source_lower = r.source.lower()
            if 'drug_general' in source_lower or ('faiss' in source_lower and 'ddi' not in source_lower and 'food' not in source_lower):
                drug_info.append(r.text)
            elif 'drug_interactions' in source_lower or 'ddi' in source_lower:
                ddi_info.append(r.text)
            elif 'food' in source_lower:
                food_info.append(r.text)
            elif 'web' in source_lower:
                web_info.append(r.text)
            else:
                # Default to drug_info if unclear
                drug_info.append(r.text)
        
        # Build structured context
        context_parts = []
        if drug_info:
            context_parts.append("[GENERAL DRUG INFORMATION]\n" + "\n".join(drug_info))
        if ddi_info:
            context_parts.append("[DRUG-DRUG INTERACTIONS]\n" + "\n".join(ddi_info))
        if food_info:
            context_parts.append("[FOOD INTERACTIONS]\n" + "\n".join(food_info))
        if web_info:
            context_parts.append("[EXTERNAL EVIDENCE]\n" + "\n".join(web_info))
        
        context = "\n\n".join(context_parts) if context_parts else "\n\n".join([r.text for r in top_results])
        
        # Determine primary source
        primary_source = 'FAISS' if faiss_results and faiss_results[0].score > 0.6 else 'Web'
        
        # === Calculate relevance-adjusted confidence ===
        # Base confidence from retrieval score
        base_confidence = float(top_results[0].score)
        
        # Calculate query-context relevance
        relevance_score = self._calculate_query_context_relevance(query, context)
        
        # Apply redundancy penalty to prevent repetitive context
        try:
            from app.services.interaction_validator import redundancy_penalty
            redundancy_score = redundancy_penalty(context)
            # Penalize repetitive context heavily
            redundancy_penalty_factor = max(0.5, redundancy_score)
        except ImportError:
            redundancy_penalty_factor = 1.0
        
        # Adjust confidence based on relevance and redundancy
        final_confidence = base_confidence * relevance_score * redundancy_penalty_factor
        
        pipeline_log['step6_integrated_results'] = len(top_results)
        pipeline_log['step6_final_confidence'] = final_confidence
        pipeline_log['step6_relevance_score'] = relevance_score
        pipeline_log['step6_base_confidence'] = base_confidence
        
        # === STEP 7: Response Generation (handled by caller with LLM) ===
        
        return {
            'intent': 'medical',
            'retrieved_context': context,
            'source': primary_source,
            'confidence_score': final_confidence,
            'pipeline_steps': pipeline_log
        }
    
    def _basic_retrieval(self, query: str) -> List[RetrievalResult]:
        """Basic retrieval without LangChain"""
        query_lower = query.lower()
        is_interaction_query = any(word in query_lower for word in ['interact', 'combination', 'together', 'with', 'between'])
        is_what_is_query = any(word in query_lower for word in ['what is', 'tell me about', 'describe', 'explain', 'what are'])
        
        faiss_results = []
        
        if is_what_is_query:
            # For "what is" queries, prioritize drug general info over interactions
            faiss_results.extend(self.faiss_engine.search(query, 'drug', k=3))
            faiss_results.extend(self.faiss_engine.search(query, 'ddi', k=1))
            faiss_results.extend(self.faiss_engine.search(query, 'food', k=1))
        elif is_interaction_query:
            # For interaction queries, prioritize DDI index
            faiss_results.extend(self.faiss_engine.search(query, 'ddi', k=3))
            faiss_results.extend(self.faiss_engine.search(query, 'drug', k=1))
            faiss_results.extend(self.faiss_engine.search(query, 'food', k=1))
        else:
            # Default: search all indices
            faiss_results = self.faiss_engine.search_all_indices(query, k_per_index=2)
        
        # Filter results to ensure they mention drugs from the query
        faiss_results = self._filter_results_by_drug_names(query, faiss_results)
        
        return faiss_results
    
    def _filter_results_by_drug_names(self, query: str, results: List[RetrievalResult]) -> List[RetrievalResult]:
        """Filter results to only include those mentioning drugs from query"""
        query_lower = query.lower()
        
        # Extract drug names from query - expand list to include more drugs
        known_drugs = ['aspirin', 'warfarin', 'metformin', 'ibuprofen', 'lisinopril', 
                      'lepirudin', 'apixaban', 'dabigatran', 'alcohol', 'acetaminophen',
                      'nsaid', 'nsaids', 'cetuximab', 'pozelimab', 'naproxen', 'acetaminophen']
        
        # Extract capitalized words (likely drug names)
        query_words = set(re.findall(r'\b[A-Z][a-z]+\b', query))
        query_drugs = []
        
        # Check for drug mentions in query
        for word in query_words:
            word_lower = word.lower()
            if word_lower in known_drugs:
                query_drugs.append(word_lower)
        
        # Also check lowercase mentions
        for drug in known_drugs:
            if drug in query_lower and drug not in query_drugs:
                query_drugs.append(drug)
        
        # Special handling for "NSAIDs" or "NSAID"
        if any(word in query_lower for word in ['nsaid', 'nsaids']):
            query_drugs.extend(['nsaid', 'nsaids', 'ibuprofen', 'aspirin', 'naproxen'])  # Common NSAIDs
        
        if not query_drugs:
            # No specific drugs found, return all results
            return results
        
        # Filter: results must mention at least one drug from query
        filtered = []
        for result in results:
            result_lower = result.text.lower()
            # Must mention at least one drug from query
            if any(drug in result_lower for drug in query_drugs):
                filtered.append(result)
            # Keep very high scoring results even if drug match is weak
            elif result.score > 0.95:
                filtered.append(result)
        
        # If filtering removed everything, return original results
        return filtered if filtered else results

