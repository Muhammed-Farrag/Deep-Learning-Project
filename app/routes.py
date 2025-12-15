"""
API Routes Blueprint
Implements all REST endpoints with Pydantic validation
"""

from flask import Blueprint, request, jsonify, current_app
from pydantic import ValidationError
import logging

from app.models import (
    ChatRequest,
    ChatResponse,
    SessionCreate,
    SessionReset,
    HealthCheck,
    SessionHistory,
)
from app.services.safety import (
    generate_safe_response, PromptTemplates, create_safe_prompt
)

logger = logging.getLogger(__name__)

# Create blueprint
api_bp = Blueprint('api', __name__)


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_session_manager():
    """Get session manager from app extensions"""
    return current_app.extensions['session_manager']


def get_rag_engine():
    """Get RAG engine from app extensions"""
    return current_app.extensions['rag_engine']


# ============================================================================
# API ENDPOINTS
# ============================================================================

@api_bp.route('/health', methods=['GET'])
def health_check():
    """
    Health check endpoint
    
    Returns:
        200: Service health status
    """
    try:
        health = HealthCheck(
            status="healthy",
            service="Medical RAG Assistant API",
            version="2.0.0"
        )
        return jsonify(health.dict()), 200
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return jsonify({"status": "unhealthy", "error": str(e)}), 500


@api_bp.route('/session/create', methods=['POST'])
def create_session():
    """
    Create a new conversation session
    
    Returns:
        201: New session created
    """
    try:
        session_manager = get_session_manager()
        session_id = session_manager.create_session()
        
        response = SessionCreate(
            session_id=session_id,
            message="Session created successfully"
        )
        
        logger.info(f"Session created: {session_id}")
        return jsonify(response.dict()), 201
        
    except Exception as e:
        logger.error(f"Session creation failed: {str(e)}")
        return jsonify({"error": "Session creation failed"}), 500


@api_bp.route('/chat', methods=['POST'])
def chat():
    """
    Main chat endpoint - implements 7-Step RAG Pipeline
    
    Request Body:
        {
            "query": str,
            "session_id": str (optional),
            "include_context": bool (optional)
        }
    
    Returns:
        200: Chat response
        400: Invalid request
        500: Processing error
    """
    try:
        # Validate request with Pydantic
        data = request.get_json()
        chat_request = ChatRequest(**data)
        
        session_manager = get_session_manager()
        rag_engine = get_rag_engine()
        
        # Get or create session
        session_id = chat_request.session_id
        if not session_id or not session_manager.get_session(session_id):
            session_id = session_manager.create_session()
            logger.info(f"Auto-created session: {session_id}")
        
        # Get conversation context for multi-turn understanding
        conversation_context = session_manager.get_context_window(session_id, window_size=3)
        
        # ========================================================================
        # EXECUTE 7-STEP RAG PIPELINE
        # ========================================================================
        
        logger.info(f"Processing query: {chat_request.query[:50]}...")
        
        rag_result = rag_engine.process_query(
            query=chat_request.query,
            history=None  # Can pass conversation context if needed
        )
        
        logger.info(f"RAG Pipeline completed: {rag_result['pipeline_steps']}")
        
        # ========================================================================
        # HANDLE DIFFERENT INTENTS
        # ========================================================================
        
        if rag_result['intent'] == 'greeting':
            response_text = PromptTemplates.get_greeting()
            source = 'System'
            warnings = []
            
        elif rag_result['intent'] == 'identity':
            response_text = PromptTemplates.get_identity()
            source = 'System'
            warnings = []
            
        else:  # Medical query
            context = rag_result['retrieved_context']
            source = rag_result['source']
            
            if not context:
                response_text = PromptTemplates.get_no_context()
                warnings = []
            else:
                # Generate safe response with decorator
                response_text, warnings = generate_safe_response(context, chat_request.query)

        # ========================================================================
        # ADD TO SESSION HISTORY
        # ========================================================================
        
        session_manager.add_turn(
            session_id=session_id,
            query=chat_request.query,
            response=response_text,
            source=source,
            confidence_score=rag_result.get('confidence_score'),
            intent=rag_result['intent']
        )
        
        # ========================================================================
        # BUILD RESPONSE
        # ========================================================================
        
        chat_response = ChatResponse(
            response=response_text,
            source=source,
            intent=rag_result['intent'],
            session_id=session_id,
            is_safe=len(warnings) == 0,
            confidence_score=rag_result.get('confidence_score'),
            context=rag_result['retrieved_context'] if chat_request.include_context else None,
            warnings=warnings if warnings else None,
        )
        
        logger.info(f"Response generated (confidence: {rag_result.get('confidence_score', 0):.2f})")
        
        return jsonify(chat_response.dict(exclude_none=True)), 200
        
    except ValidationError as e:
        logger.warning(f"Validation error: {e.errors()}")
        return jsonify({
            "error": "Invalid request",
            "details": e.errors()
        }), 400
        
    except Exception as e:
        logger.error(f"Chat processing error: {str(e)}", exc_info=True)
        return jsonify({
            "error": "Failed to process query",
            "message": str(e)
        }), 500


@api_bp.route('/session/history', methods=['GET'])
def get_session_history():
    """
    Get conversation history for a session
    
    Query Params:
        session_id: str
        
    Returns:
        200: Session history
        400: Missing session_id
        404: Session not found
    """
    try:
        session_id = request.args.get('session_id')
        
        if not session_id:
            return jsonify({"error": "Missing session_id parameter"}), 400
        
        session_manager = get_session_manager()
        history = session_manager.get_history(session_id)
        
        if history is None:
            return jsonify({"error": "Session not found"}), 404
        
        response = SessionHistory(
            session_id=session_id,
            history=history,
            count=len(history)
        )
        
        return jsonify(response.dict()), 200
        
    except Exception as e:
        logger.error(f"History retrieval error: {str(e)}")
        return jsonify({"error": "Failed to retrieve history"}), 500


@api_bp.route('/session/reset', methods=['POST'])
def reset_session():
    """
    Reset/clear a session's history
    
    Request Body:
        {
            "session_id": str
        }
        
    Returns:
        200: Session reset
        400: Invalid request
        404: Session not found
    """
    try:
        data = request.get_json()
        reset_request = SessionReset(**data)
        
        session_manager = get_session_manager()
        
        if not session_manager.get_session(reset_request.session_id):
            return jsonify({"error": "Session not found"}), 404
        
        session_manager.clear_session(reset_request.session_id)
        
        logger.info(f"Session reset: {reset_request.session_id}")
        
        return jsonify({
            "message": "Session reset successfully",
            "session_id": reset_request.session_id
        }), 200
        
    except ValidationError as e:
        return jsonify({
            "error": "Invalid request",
            "details": e.errors()
        }), 400
        
    except Exception as e:
        logger.error(f"Session reset error: {str(e)}")
        return jsonify({"error": "Failed to reset session"}), 500


@api_bp.route('/session/delete', methods=['DELETE'])
def delete_session():
    """
    Delete a session entirely
    
    Request Body:
        {
            "session_id": str
        }
        
    Returns:
        200: Session deleted
        400: Invalid request
        404: Session not found
    """
    try:
        data = request.get_json()
        
        if not data or 'session_id' not in data:
            return jsonify({"error": "Missing session_id"}), 400
        
        session_id = data['session_id']
        session_manager = get_session_manager()
        
        if session_manager.delete_session(session_id):
            logger.info(f"Session deleted: {session_id}")
            return jsonify({"message": "Session deleted successfully"}), 200
        else:
            return jsonify({"error": "Session not found"}), 404
            
    except Exception as e:
        logger.error(f"Session deletion error: {str(e)}")
        return jsonify({"error": "Failed to delete session"}), 500


@api_bp.route('/stats', methods=['GET'])
def get_stats():
    """
    Get system statistics
    
    Returns:
        200: System stats
    """
    try:
        session_manager = get_session_manager()
        
        stats = {
            "active_sessions": session_manager.get_session_count(),
            "service": "Medical RAG Assistant",
            "version": "2.0.0",
            "pipeline": "7-Step Advanced RAG"
        }
        
        return jsonify(stats), 200
        
    except Exception as e:
        logger.error(f"Stats error: {str(e)}")
        return jsonify({"error": "Failed to retrieve stats"}), 500


# ============================================================================
# ERROR HANDLERS (Blueprint-level)
# ============================================================================

@api_bp.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Endpoint not found"}), 404


@api_bp.errorhandler(405)
def method_not_allowed(error):
    return jsonify({"error": "Method not allowed"}), 405

