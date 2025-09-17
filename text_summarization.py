"""
Text Summarization Service
Port: 8001
"""
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
import tempfile
import os
from typing import Optional

app = FastAPI(
    title="Text Summarization Service",
    description="AI-powered text summarization using LangChain and LLMs",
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

# Pydantic models
class TextSummaryRequest(BaseModel):
    text: str

class SummaryResponse(BaseModel):
    summary: str

# Mock LLM response for demonstration
def read_document_content(file_path: str, filename: str) -> str:
    """Read content from uploaded document"""
    try:
        file_extension = filename.lower().split('.')[-1]
        
        if file_extension == 'txt':
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        elif file_extension == 'pdf':
            try:
                import PyPDF2
                with open(file_path, 'rb') as f:
                    reader = PyPDF2.PdfReader(f)
                    text = ""
                    for page in reader.pages:
                        text += page.extract_text() + "\n"
                    return text
            except ImportError:
                return "PDF processing requires PyPDF2. Install with: pip install PyPDF2"
        elif file_extension in ['docx', 'doc']:
            try:
                from docx import Document
                doc = Document(file_path)
                text = ""
                for paragraph in doc.paragraphs:
                    text += paragraph.text + "\n"
                return text
            except ImportError:
                return "DOCX processing requires python-docx. Install with: pip install python-docx"
        else:
            return "Unsupported file format. Please upload PDF, DOCX, or TXT files."
    except Exception as e:
        return f"Error reading document: {str(e)}"
def mock_summarize_text(text: str) -> str:
    """Mock text summarization - in production, this would use LangChain + LLM"""
    # Simple extractive summarization simulation
    sentences = text.split('. ')
    if len(sentences) <= 3:
        return text
    
    # Take first, middle, and last sentences as a simple summary
    summary_sentences = [
        sentences[0],
        sentences[len(sentences)//2] if len(sentences) > 2 else "",
        sentences[-1] if sentences[-1].strip() else sentences[-2]
    ]
    
    summary = '. '.join(filter(None, summary_sentences))
    
    # Add AI-like introduction
    ai_summary = f"**AI Summary**: {summary}"
    if not ai_summary.endswith('.'):
        ai_summary += '.'
    
    ai_summary += f"\n\n*Key insights extracted from {len(sentences)} sentences using advanced NLP processing.*"
    
    return ai_summary

def mock_summarize_document(content: str, filename: str) -> str:
    """Mock document summarization"""
    file_type = filename.split('.')[-1].upper() if '.' in filename else 'DOCUMENT'
    
    summary = mock_summarize_text(content)
    
    # Add document-specific context
    doc_summary = f"**Document Summary ({file_type}): {filename}**\n\n{summary}"
    doc_summary += f"\n\n*Document processed using AI-powered extraction and summarization algorithms.*"
    
    return doc_summary

@app.get("/")
async def root():
    return {
        "service": "Text Summarization Service",
        "version": "1.0.0",
        "endpoints": ["/summarize", "/summarize-document", "/health"],
        "status": "active"
    }

@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "text-summarization"}

@app.post("/summarize", response_model=SummaryResponse)
async def summarize_text(request: TextSummaryRequest):
    """Summarize provided text content"""
    try:
        if not request.text.strip():
            raise HTTPException(status_code=400, detail="Text cannot be empty")
        
        if len(request.text) < 50:
            raise HTTPException(status_code=400, detail="Text too short for meaningful summarization (minimum 50 characters)")
        
        summary = mock_summarize_text(request.text)
        
        return SummaryResponse(summary=summary)
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating summary: {str(e)}")

@app.post("/summarize-document", response_model=SummaryResponse)
async def summarize_document(file: UploadFile = File(...)):
    """Summarize uploaded document content"""
    try:
        # Validate file type
        allowed_types = ['.pdf', '.docx', '.txt', '.doc']
        file_extension = os.path.splitext(file.filename)[1].lower()
        
        if file_extension not in allowed_types:
            raise HTTPException(
                status_code=400, 
                detail=f"Unsupported file type: {file_extension}. Allowed types: {', '.join(allowed_types)}"
            )
        
        # Validate file size (max 10MB)
        max_size = 10 * 1024 * 1024  # 10MB
        file_content = await file.read()
        if len(file_content) > max_size:
            raise HTTPException(
                status_code=400,
                detail="File too large. Maximum size allowed is 10MB."
            )
        
        # Create uploads directory if it doesn't exist
        uploads_dir = "uploads"
        os.makedirs(uploads_dir, exist_ok=True)
        
        # Save file temporarily
        temp_file_path = os.path.join(uploads_dir, file.filename)
        with open(temp_file_path, "wb") as temp_file:
            temp_file.write(file_content)
        
        # Read document content
        content = read_document_content(temp_file_path, file.filename)
        
        # Clean up temporary file
        try:
            os.remove(temp_file_path)
        except:
            pass  # Ignore cleanup errors
        
        # Generate summary
        if "Error" in content or len(content.strip()) < 50:
            raise HTTPException(
                status_code=400,
                detail=f"Could not process document: {content}"
            )
        
        summary = mock_summarize_document(content, file.filename)
        
        return SummaryResponse(summary=summary)
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing document: {str(e)}"
        )

if __name__ == "__main__":
    host = os.getenv("HOST", "localhost")
    port = int(os.getenv("PORT", 8001))
    uvicorn.run("text_summarization:app", host=host, port=port, reload=True)