"""
Flask Backend API for Medical RAG Assistant
Following SOLID principles with clean architecture
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
from typing import Dict, List
import uuid
from datetime import datetime

# Import our modules
from rag_pipeline import RAGPipelineFactory, RAGPipeline
from safety import PromptTemplateManager, SafetyValidator


# ============================================================================
# Session Management (Single Responsibility Principle)
# ============================================================================

class SessionManager:
    """Manages conversation sessions and history"""
    
    def __init__(self):
        self.sessions: Dict[str, List[Dict]] = {}
    
    def create_session(self) -> str:
        """Create a new session and return session ID"""
        session_id = str(uuid.uuid4())
        self.sessions[session_id] = []
        return session_id
    
    def get_history(self, session_id: str) -> List[Dict]:
        """Get conversation history for a session"""
        return self.sessions.get(session_id, [])
    
    def add_to_history(self, session_id: str, query: str, response: str, source: str):
        """Add a conversation turn to history"""
        if session_id not in self.sessions:
            self.sessions[session_id] = []
        
        self.sessions[session_id].append({
            "query": query,
            "response": response,
            "source": source,
            "timestamp": datetime.now().isoformat()
        })
    
    def clear_session(self, session_id: str):
        """Clear a session's history"""
        if session_id in self.sessions:
            self.sessions[session_id] = []
    
    def delete_session(self, session_id: str):
        """Delete a session entirely"""
        if session_id in self.sessions:
            del self.sessions[session_id]


# ============================================================================
# Medical RAG Service (Business Logic Layer)
# ============================================================================

class MedicalRAGService:
    """
    Service layer that orchestrates RAG pipeline and safety validation
    Following Single Responsibility and Dependency Inversion principles
    """
    
    def __init__(self, rag_pipeline: RAGPipeline):
        self.rag_pipeline = rag_pipeline
        self.template_manager = PromptTemplateManager()
        self.safety_validator = SafetyValidator()
    
    def process_query(self, query: str, history: List[Dict] = None) -> Dict:
        """
        Process a user query through the complete RAG pipeline
        Returns: {response, source, context, intent, is_safe, warnings}
        """
        # Step 1: Run RAG pipeline
        result = self.rag_pipeline.process_query(query, history)
        
        # Step 2: Handle non-medical intents
        if result['intent'] == 'greeting':
            response = self.template_manager.get_greeting_response()
            return {
                "response": response,
                "source": "Rule-based",
                "context": "",
                "intent": "greeting",
                "is_safe": True,
                "warnings": []
            }
        
        if result['intent'] == 'identity':
            response = self.template_manager.get_identity_response()
            return {
                "response": response,
                "source": "Rule-based",
                "context": "",
                "intent": "identity",
                "is_safe": True,
                "warnings": []
            }
        
        # Step 3: Handle medical queries
        context = result['context']
        
        if not context or context == "No relevant information found.":
            response = self.template_manager.get_no_context_response()
            return {
                "response": response,
                "source": result['source'],
                "context": context,
                "intent": "medical",
                "is_safe": True,
                "warnings": []
            }
        
        # Step 4: Generate LLM response with safety prompt
        prompt = self.template_manager.get_medical_query_prompt(
            query=query,
            context=context,
            history=history
        )
        
        # Use LLM generator from pipeline
        raw_response = self.rag_pipeline.llm_generator.generate(prompt)
        
        # Step 5: Safety validation
        is_safe, warnings = self.safety_validator.validate_response(raw_response)
        
        # Step 6: Add disclaimer
        final_response = self.safety_validator.add_disclaimer(raw_response)
        
        return {
            "response": final_response,
            "source": result['source'],
            "context": context,
            "intent": "medical",
            "is_safe": is_safe,
            "warnings": warnings
        }


# ============================================================================
# Flask Application Setup
# ============================================================================

def create_app() -> Flask:
    """Application factory pattern"""
    app = Flask(__name__)
    CORS(app)  # Enable CORS for frontend integration
    
    # Initialize components
    rag_pipeline = RAGPipelineFactory.create_mock_pipeline()
    medical_service = MedicalRAGService(rag_pipeline)
    session_manager = SessionManager()
    
    # ========================================================================
    # API Routes
    # ========================================================================
    
    @app.route('/')
    def index():
        """Serve the main frontend page"""
        from flask import render_template
        return render_template('index.html')
    
    @app.route('/health', methods=['GET'])
    def health_check():
        """Health check endpoint"""
        return jsonify({
            "status": "healthy",
            "service": "Medical RAG Assistant API",
            "version": "1.0.0"
        }), 200
    
    @app.route('/session/create', methods=['POST'])
    def create_session():
        """Create a new conversation session"""
        session_id = session_manager.create_session()
        return jsonify({
            "session_id": session_id,
            "message": "Session created successfully"
        }), 201
    
    @app.route('/chat', methods=['POST'])
    def chat():
        """
        Main chat endpoint
        Expected JSON: {
            "query": str,
            "session_id": str (optional),
            "history": List[Dict] (optional, for backward compatibility)
        }
        """
        try:
            data = request.get_json()
            
            if not data or 'query' not in data:
                return jsonify({
                    "error": "Missing 'query' field in request body"
                }), 400
            
            query = data['query'].strip()
            
            if not query:
                return jsonify({
                    "error": "Query cannot be empty"
                }), 400
            
            # Get or create session
            session_id = data.get('session_id')
            if not session_id:
                session_id = session_manager.create_session()
            
            # Get history (prioritize session manager over passed history)
            history = session_manager.get_history(session_id)
            if not history and 'history' in data:
                history = data['history']
            
            # Process query through RAG service
            result = medical_service.process_query(query, history)
            
            # Add to session history
            session_manager.add_to_history(
                session_id=session_id,
                query=query,
                response=result['response'],
                source=result['source']
            )
            
            # Build response
            response_data = {
                "response": result['response'],
                "source": result['source'],
                "intent": result['intent'],
                "session_id": session_id,
                "is_safe": result['is_safe']
            }
            
            # Include warnings if any safety issues
            if result['warnings']:
                response_data['warnings'] = result['warnings']
            
            # Include context for debugging (optional)
            if data.get('include_context', False):
                response_data['context'] = result['context']
            
            return jsonify(response_data), 200
            
        except Exception as e:
            return jsonify({
                "error": "Internal server error",
                "message": str(e)
            }), 500
    
    @app.route('/session/reset', methods=['POST'])
    def reset_session():
        """
        Reset/clear a session's history
        Expected JSON: {"session_id": str}
        """
        try:
            data = request.get_json()
            
            if not data or 'session_id' not in data:
                return jsonify({
                    "error": "Missing 'session_id' field in request body"
                }), 400
            
            session_id = data['session_id']
            session_manager.clear_session(session_id)
            
            return jsonify({
                "message": "Session history cleared successfully",
                "session_id": session_id
            }), 200
            
        except Exception as e:
            return jsonify({
                "error": "Internal server error",
                "message": str(e)
            }), 500
    
    @app.route('/session/history', methods=['GET'])
    def get_session_history():
        """
        Get conversation history for a session
        Query param: session_id
        """
        try:
            session_id = request.args.get('session_id')
            
            if not session_id:
                return jsonify({
                    "error": "Missing 'session_id' query parameter"
                }), 400
            
            history = session_manager.get_history(session_id)
            
            return jsonify({
                "session_id": session_id,
                "history": history,
                "count": len(history)
            }), 200
            
        except Exception as e:
            return jsonify({
                "error": "Internal server error",
                "message": str(e)
            }), 500
    
    @app.route('/session/delete', methods=['DELETE'])
    def delete_session():
        """
        Delete a session entirely
        Expected JSON: {"session_id": str}
        """
        try:
            data = request.get_json()
            
            if not data or 'session_id' not in data:
                return jsonify({
                    "error": "Missing 'session_id' field in request body"
                }), 400
            
            session_id = data['session_id']
            session_manager.delete_session(session_id)
            
            return jsonify({
                "message": "Session deleted successfully"
            }), 200
            
        except Exception as e:
            return jsonify({
                "error": "Internal server error",
                "message": str(e)
            }), 500
    
    # ========================================================================
    # Error Handlers
    # ========================================================================
    
    @app.errorhandler(404)
    def not_found(error):
        return jsonify({
            "error": "Endpoint not found",
            "message": "The requested endpoint does not exist"
        }), 404
    
    @app.errorhandler(405)
    def method_not_allowed(error):
        return jsonify({
            "error": "Method not allowed",
            "message": "The HTTP method is not allowed for this endpoint"
        }), 405
    
    @app.errorhandler(500)
    def internal_error(error):
        return jsonify({
            "error": "Internal server error",
            "message": "An unexpected error occurred"
        }), 500
    
    return app


# ============================================================================
# Application Entry Point
# ============================================================================

if __name__ == '__main__':
    app = create_app()
    print("=" * 80)
    print("🏥 Medical RAG Assistant API")
    print("=" * 80)
    print("Server starting on http://localhost:5002")
    print("\nAvailable endpoints:")
    print("  GET  /health              - Health check")
    print("  POST /session/create      - Create new session")
    print("  POST /chat                - Send a query")
    print("  POST /session/reset       - Clear session history")
    print("  GET  /session/history     - Get session history")
    print("  DELETE /session/delete    - Delete session")
    print("\nExample usage:")
    print('  curl -X POST http://localhost:5002/chat \\')
    print('       -H "Content-Type: application/json" \\')
    print('       -d \'{"query": "What is the interaction between aspirin and warfarin?"}\'')
    print("=" * 80)
    
    # Use port 5002 to avoid conflicts
    app.run(debug=True, host='0.0.0.0', port=5002)

