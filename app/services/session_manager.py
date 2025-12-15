"""
Session Manager for Multi-Turn Conversations
Handles conversation state and history
"""

import uuid
from datetime import datetime
from typing import Dict, List, Optional
from dataclasses import dataclass, asdict
import logging

logger = logging.getLogger(__name__)


@dataclass
class ConversationTurn:
    """Single turn in a conversation"""
    query: str
    response: str
    source: str
    timestamp: datetime
    confidence_score: Optional[float] = None
    intent: Optional[str] = None
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization"""
        data = asdict(self)
        data['timestamp'] = self.timestamp.isoformat()
        return data


class Session:
    """Represents a single conversation session"""
    
    def __init__(self, session_id: str):
        self.session_id = session_id
        self.created_at = datetime.utcnow()
        self.history: List[ConversationTurn] = []
        self.metadata: Dict = {
            'total_queries': 0,
            'faiss_hits': 0,
            'web_searches': 0
        }
    
    def add_turn(
        self, 
        query: str, 
        response: str, 
        source: str,
        confidence_score: Optional[float] = None,
        intent: Optional[str] = None
    ):
        """Add a conversation turn to history"""
        turn = ConversationTurn(
            query=query,
            response=response,
            source=source,
            timestamp=datetime.utcnow(),
            confidence_score=confidence_score,
            intent=intent
        )
        self.history.append(turn)
        
        # Update metadata
        self.metadata['total_queries'] += 1
        if source == 'FAISS':
            self.metadata['faiss_hits'] += 1
        elif source == 'Web':
            self.metadata['web_searches'] += 1
        
        logger.debug(f"Added turn to session {self.session_id}: {query[:50]}...")
    
    def get_history(self, last_n: Optional[int] = None) -> List[Dict]:
        """
        Get conversation history
        
        Args:
            last_n: If specified, return only last N turns
            
        Returns:
            List of conversation turns as dictionaries
        """
        history = self.history[-last_n:] if last_n else self.history
        return [turn.to_dict() for turn in history]
    
    def get_context_window(self, window_size: int = 3) -> str:
        """
        Get recent conversation context for multi-turn understanding
        
        Args:
            window_size: Number of recent turns to include
            
        Returns:
            Formatted context string
        """
        recent_turns = self.history[-window_size:]
        if not recent_turns:
            return ""
        
        context_parts = []
        for turn in recent_turns:
            context_parts.append(f"User: {turn.query}")
            context_parts.append(f"Assistant: {turn.response}")
        
        return "\n".join(context_parts)
    
    def clear(self):
        """Clear conversation history while keeping session ID"""
        self.history = []
        self.metadata = {
            'total_queries': 0,
            'faiss_hits': 0,
            'web_searches': 0
        }
        logger.info(f"Cleared session {self.session_id}")
    
    def to_dict(self) -> Dict:
        """Convert session to dictionary"""
        return {
            'session_id': self.session_id,
            'created_at': self.created_at.isoformat(),
            'history': self.get_history(),
            'metadata': self.metadata
        }


class SessionManager:
    """
    Manages multiple conversation sessions
    Thread-safe session storage and retrieval
    """
    
    def __init__(self, max_sessions: int = 1000):
        self.sessions: Dict[str, Session] = {}
        self.max_sessions = max_sessions
        logger.info(f"Session Manager initialized (max: {max_sessions} sessions)")
    
    def create_session(self) -> str:
        """
        Create a new session
        
        Returns:
            New session ID (UUID)
        """
        session_id = str(uuid.uuid4())
        self.sessions[session_id] = Session(session_id)
        
        # Cleanup old sessions if limit exceeded
        if len(self.sessions) > self.max_sessions:
            self._cleanup_oldest_sessions()
        
        logger.info(f"Created session: {session_id}")
        return session_id
    
    def get_session(self, session_id: str) -> Optional[Session]:
        """
        Retrieve a session by ID
        
        Args:
            session_id: Session identifier
            
        Returns:
            Session object or None if not found
        """
        return self.sessions.get(session_id)
    
    def add_turn(
        self,
        session_id: str,
        query: str,
        response: str,
        source: str,
        confidence_score: Optional[float] = None,
        intent: Optional[str] = None
    ) -> bool:
        """
        Add a conversation turn to a session
        
        Returns:
            True if successful, False if session not found
        """
        session = self.get_session(session_id)
        if not session:
            logger.warning(f"Session not found: {session_id}")
            return False
        
        session.add_turn(query, response, source, confidence_score, intent)
        return True
    
    def get_history(self, session_id: str, last_n: Optional[int] = None) -> Optional[List[Dict]]:
        """Get conversation history for a session"""
        session = self.get_session(session_id)
        if not session:
            return None
        return session.get_history(last_n)
    
    def get_context_window(self, session_id: str, window_size: int = 3) -> str:
        """Get recent conversation context"""
        session = self.get_session(session_id)
        if not session:
            return ""
        return session.get_context_window(window_size)
    
    def clear_session(self, session_id: str) -> bool:
        """Clear a session's history"""
        session = self.get_session(session_id)
        if not session:
            return False
        session.clear()
        return True
    
    def delete_session(self, session_id: str) -> bool:
        """Delete a session entirely"""
        if session_id in self.sessions:
            del self.sessions[session_id]
            logger.info(f"Deleted session: {session_id}")
            return True
        return False
    
    def get_session_count(self) -> int:
        """Get total number of active sessions"""
        return len(self.sessions)
    
    def get_session_metadata(self, session_id: str) -> Optional[Dict]:
        """Get metadata for a session"""
        session = self.get_session(session_id)
        if not session:
            return None
        return session.metadata
    
    def _cleanup_oldest_sessions(self):
        """Remove oldest sessions to stay within limit"""
        if len(self.sessions) <= self.max_sessions:
            return
        
        # Sort by creation time
        sorted_sessions = sorted(
            self.sessions.items(),
            key=lambda x: x[1].created_at
        )
        
        # Remove oldest 10%
        num_to_remove = len(self.sessions) - self.max_sessions
        for session_id, _ in sorted_sessions[:num_to_remove]:
            del self.sessions[session_id]
            logger.info(f"Cleaned up old session: {session_id}")

