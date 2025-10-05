"""
RAG Utilities Module
Helper functions for RAG operations
"""

import re
from typing import List, Dict, Any

def clean_text(text: str) -> str:
    """Clean and preprocess text for RAG operations"""
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    # Remove special characters but keep basic punctuation
    text = re.sub(r'[^\w\s.,!?;:-]', '', text)
    return text.strip()

def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 100) -> List[str]:
    """Split text into overlapping chunks"""
    words = text.split()
    chunks = []
    
    for i in range(0, len(words), chunk_size - overlap):
        chunk = ' '.join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    
    return chunks

def create_embeddings(texts: List[str]) -> List[List[float]]:
    """Create embeddings for texts (placeholder implementation)"""
    # This would typically use sentence-transformers or similar
    return [[0.0] * 384 for _ in texts]  # Placeholder 384-dim embeddings

if __name__ == "__main__":
    # Test the functions
    sample_text = "This is a sample text for testing RAG utilities. " * 10
    print("Original text:", sample_text[:100] + "...")
    print("Cleaned text:", clean_text(sample_text)[:100] + "...")
    print("Number of chunks:", len(chunk_text(sample_text, 50, 10)))
