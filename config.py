"""
Configuration Module
Loads and manages environment variables for the RAG project
"""

import os
from dotenv import load_dotenv
from pathlib import Path

# Load environment variables from .env file
load_dotenv()

class Config:
    """Configuration class to manage all environment variables"""
    
    # API Keys
    OPENAI_API_KEY = os.getenv('OPENAI_API_KEY', '')
    GEMINI_API_KEY = os.getenv('GEMINI_API_KEY', '')
    HUGGINGFACE_API_KEY = os.getenv('HUGGINGFACE_API_KEY', '')
    ANTHROPIC_API_KEY = os.getenv('ANTHROPIC_API_KEY', '')
    
    # Database Configuration
    DATABASE_URL = os.getenv('DATABASE_URL', 'sqlite:///rag_database.db')
    VECTOR_DB_PATH = os.getenv('VECTOR_DB_PATH', './vector_db')
    CHROMA_PERSIST_DIRECTORY = os.getenv('CHROMA_PERSIST_DIR', './db/chroma')
    
    # Model Configuration
    EMBEDDING_MODEL = os.getenv('EMBEDDING_MODEL', 'sentence-transformers/all-MiniLM-L6-v2')
    LLM_MODEL = os.getenv('LLM_MODEL', 'gpt-3.5-turbo')
    MAX_TOKENS = int(os.getenv('MAX_TOKENS', '1000'))
    TEMPERATURE = float(os.getenv('TEMPERATURE', '0.7'))
    
    # RAG Settings
    CHUNK_SIZE = int(os.getenv('CHUNK_SIZE', '1000'))
    CHUNK_OVERLAP = int(os.getenv('CHUNK_OVERLAP', '100'))
    TOP_K_RESULTS = int(os.getenv('TOP_K_RESULTS', '5'))
    SIMILARITY_THRESHOLD = float(os.getenv('SIMILARITY_THRESHOLD', '0.7'))
    
    # Server Configuration
    HOST = os.getenv('HOST', 'localhost')
    PORT = int(os.getenv('PORT', '8000'))
    DEBUG = os.getenv('DEBUG', 'True').lower() == 'true'
    
    # File Paths
    UPLOAD_DIRECTORY = Path(os.getenv('UPLOAD_DIRECTORY', './uploads'))
    OUTPUT_DIRECTORY = Path(os.getenv('OUTPUT_DIRECTORY', './outputs'))
    LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO')
    
    @classmethod
    def create_directories(cls):
        """Create necessary directories if they don't exist"""
        cls.UPLOAD_DIRECTORY.mkdir(exist_ok=True)
        cls.OUTPUT_DIRECTORY.mkdir(exist_ok=True)
        Path(cls.VECTOR_DB_PATH).mkdir(exist_ok=True)
        Path(cls.CHROMA_PERSIST_DIRECTORY).mkdir(exist_ok=True)
    
    @classmethod
    def validate_config(cls):
        """Validate that required configuration is present"""
        required_vars = ['OPENAI_API_KEY']
        missing_vars = []
        
        for var in required_vars:
            if not getattr(cls, var):
                missing_vars.append(var)
        
        if missing_vars:
            print(f"Warning: Missing required environment variables: {', '.join(missing_vars)}")
            print("Please update your .env file with the required API keys.")
        
        return len(missing_vars) == 0

# Create a global config instance
config = Config()

if __name__ == "__main__":
    # Test configuration loading
    print("=== RAG Project Configuration ===")
    print(f"OpenAI API Key: {'✓ Set' if config.OPENAI_API_KEY else '✗ Not set'}")
    print(f"Gemini API Key: {'✓ Set' if config.GEMINI_API_KEY else '✗ Not set'}")
    print(f"HuggingFace API Key: {'✓ Set' if config.HUGGINGFACE_API_KEY else '✗ Not set'}")
    print(f"Anthropic API Key: {'✓ Set' if config.ANTHROPIC_API_KEY else '✗ Not set'}")
    print(f"Database URL: {config.DATABASE_URL}")
    print(f"Chroma Directory: {config.CHROMA_PERSIST_DIRECTORY}")
    print(f"Embedding Model: {config.EMBEDDING_MODEL}")
    print(f"LLM Model: {config.LLM_MODEL}")
    print(f"Chunk Size: {config.CHUNK_SIZE}")
    print(f"Debug Mode: {config.DEBUG}")
    print(f"Upload Directory: {config.UPLOAD_DIRECTORY}")
    print(f"Output Directory: {config.OUTPUT_DIRECTORY}")
    
    # Create directories
    config.create_directories()
    print("\n✓ Directories created successfully")
    
    # Validate configuration
    is_valid = config.validate_config()
    print(f"Configuration Valid: {'✓ Yes' if is_valid else '✗ No'}")
