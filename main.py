"""
Secretary RAG Application - FastAPI Backend
"""

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import uvicorn
from routes import rag_routes
from services.document_processor import DocumentProcessor
from services.vector_service import VectorService
from services.ai_service import AIService

# Initialize FastAPI app
app = FastAPI(
    title="Secretary RAG Assistant",
    description="AI-powered secretary assistant with document processing and Q&A",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize services
document_processor = DocumentProcessor()
vector_service = VectorService()
ai_service = AIService()

# Include routes
app.include_router(rag_routes.router, prefix="/api/v1")

# Pydantic models
class QuestionRequest(BaseModel):
    question: str
    context: Optional[str] = None

class QuestionResponse(BaseModel):
    answer: str
    sources: List[str] = []
    confidence: float = 0.0

class DocumentUploadResponse(BaseModel):
    message: str
    document_id: str
    processed_chunks: int

# Root endpoint
@app.get("/")
async def root():
    return {
        "message": "Secretary RAG Assistant API",
        "version": "1.0.0",
        "status": "running"
    }

# Health check
@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "secretary-rag"}

# Question answering endpoint
@app.post("/ask", response_model=QuestionResponse)
async def ask_question(request: QuestionRequest):
    try:
        # Get relevant documents from vector database
        relevant_docs = vector_service.search(request.question, top_k=5)
        
        # Generate answer using AI
        answer = ai_service.generate_answer(
            question=request.question,
            context=relevant_docs,
            additional_context=request.context
        )
        
        return QuestionResponse(
            answer=answer,
            sources=[doc.get("source", "") for doc in relevant_docs],
            confidence=0.85  # Placeholder confidence score
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Document upload endpoint
@app.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(file: UploadFile = File(...)):
    try:
        # Process document
        content = await document_processor.process_file(file)
        
        # Store in vector database
        doc_id = vector_service.add_document(
            content=content,
            filename=file.filename,
            metadata={"type": "document", "uploaded_at": "2024-09-14"}
        )
        
        return DocumentUploadResponse(
            message="Document processed successfully",
            document_id=doc_id,
            processed_chunks=len(content.split('\n'))
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Get all documents
@app.get("/documents")
async def get_documents():
    try:
        documents = vector_service.get_all_documents()
        return {"documents": documents}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
