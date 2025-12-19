"""
Medical RAG Assistant - Flask Application Factory
Production-grade application initialization with blueprints
"""

from flask import Flask
from flask_cors import CORS
import logging
import os
from typing import Optional


def create_app(config: Optional[dict] = None) -> Flask:
    """
    Application factory pattern for Flask app creation
    
    Args:
        config: Optional configuration dictionary
        
    Returns:
        Configured Flask application instance
    """
    # Initialize Flask app with correct paths for templates and static files
    # Since we're in the 'app' package, we need to go up one level to find templates/static
    template_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'templates'))
    static_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'static'))
    
    app = Flask(
        __name__,
        template_folder=template_dir,
        static_folder=static_dir,
    )
    
    # Load configuration
    app.config.update(
        SECRET_KEY='medical-rag-assistant-secret-key',
        JSON_SORT_KEYS=False,
        MAX_CONTENT_LENGTH=16 * 1024 * 1024,  # 16MB max request size
    )
    
    if config:
        app.config.update(config)
    
    # Enable CORS
    CORS(app, resources={
        r"/*": {
            "origins": "*",
            "methods": ["GET", "POST", "DELETE"],
            "allow_headers": ["Content-Type"]
        }
    })
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Register blueprints
    from app.routes import api_bp
    app.register_blueprint(api_bp)
    
    # Initialize services
    with app.app_context():
        from app.services.session_manager import SessionManager
        from app.services.rag_engine import RAGEngine
        
        # Store services in app extensions
        app.extensions['session_manager'] = SessionManager()
        app.extensions['rag_engine'] = RAGEngine()
        
        # Optionally pre-load the model (comment out if you want lazy loading)
        try:
            from app.services.model_service import load_model
            app.logger.info("Pre-loading Stitch03 model...")
            load_model()  # This will cache the model
            app.logger.info("✓ Model pre-loaded successfully")
        except Exception as e:
            app.logger.warning(f"Could not pre-load model: {e}. Model will be loaded on first use.")
    
    @app.route('/')
    def index():
        """Serve the frontend"""
        from flask import render_template
        return render_template('index.html')
    
    @app.errorhandler(404)
    def not_found(error):
        from flask import jsonify
        return jsonify({'error': 'Endpoint not found'}), 404
    
    @app.errorhandler(500)
    def internal_error(error):
        from flask import jsonify
        app.logger.error(f'Internal error: {str(error)}')
        return jsonify({'error': 'Internal server error'}), 500
    
    app.logger.info('🏥 Medical RAG Assistant initialized')
    
    return app

