"""
Pydantic models for request/response validation
"""

from pydantic import BaseModel, Field, validator
from typing import Optional, List, Dict
from datetime import datetime


class ChatRequest(BaseModel):
    """Request model for chat endpoint"""
    query: str = Field(..., min_length=1, max_length=500, description="User query")
    session_id: Optional[str] = Field(None, description="Session identifier")
    include_context: bool = Field(False, description="Include retrieval context in response")
    
    @validator('query')
    def validate_query(cls, v):
        """Validate and sanitize query"""
        v = v.strip()
        if not v:
            raise ValueError('Query cannot be empty')
        return v


class ChatResponse(BaseModel):
    """Response model for chat endpoint"""
    response: str = Field(..., description="Assistant response")
    source: str = Field(..., description="Data source (FAISS/Web/System)")
    intent: str = Field(..., description="Detected intent")
    session_id: str = Field(..., description="Session identifier")
    is_safe: bool = Field(True, description="Safety validation status")
    confidence_score: Optional[float] = Field(None, description="Retrieval confidence")
    context: Optional[str] = Field(None, description="Retrieved context")
    warnings: Optional[List[str]] = Field(None, description="Safety warnings")


class SessionCreate(BaseModel):
    """Response model for session creation"""
    session_id: str = Field(..., description="New session identifier")
    message: str = Field(..., description="Status message")


class SessionReset(BaseModel):
    """Request model for session reset"""
    session_id: str = Field(..., description="Session to reset")


class HealthCheck(BaseModel):
    """Health check response"""
    status: str = Field(..., description="Service status")
    service: str = Field(..., description="Service name")
    version: str = Field(..., description="API version")
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ConversationTurn(BaseModel):
    """Single conversation turn"""
    query: str
    response: str
    source: str
    timestamp: datetime
    confidence_score: Optional[float] = None


class SessionHistory(BaseModel):
    """Session history response"""
    session_id: str
    history: List[ConversationTurn]
    count: int

