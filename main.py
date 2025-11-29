from fastapi import FastAPI, UploadFile, File
import fitz  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import os

app = FastAPI()

# Load embedding model
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

@app.get("/")
def home():
    return {"message": "Backend running with PDF upload!"}

@app.post("/upload_pdf")
async def upload_pdf(file: UploadFile = File(...)):
    # Read PDF bytes
    pdf_bytes = await file.read()
    text = ""

    # Extract PDF text
    pdf = fitz.open(stream=pdf_bytes, filetype="pdf")
    for page in pdf:
        text += page.get_text()

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_text(text)

    # Create vector DB folder if not exists
    if not os.path.exists("vectorstore"):
        os.makedirs("vectorstore")

    # Store vectors
    vectorstore = FAISS.from_texts(chunks, embeddings)
    vectorstore.save_local("vectorstore/index")

    return {"message": "PDF uploaded & processed successfully!", "chunks": len(chunks)}
from pydantic import BaseModel
from openai import OpenAI

class Question(BaseModel):
    question: str

@app.post("/ask")
async def ask_question(data: Question):
    question = data.question

    # Load vector DB
    vectorstore = FAISS.load_local(
        "vectorstore/index",
        embeddings,
        allow_dangerous_deserialization=True
    )

    # Retrieve relevant chunks
    docs = vectorstore.similarity_search(question, k=5)
    context = "\n\n".join([d.page_content for d in docs])

    # OpenAI client
    client = OpenAI(api_key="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")

    prompt = f"""
    Use ONLY the following context to answer the question.
    If answer not found, say 'I don't know'.

    CONTEXT:
    {context}

    QUESTION:
    {question}
    """

    completion = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )

    # *** FIXED THIS LINE ***
    answer = completion.choices[0].message.content

    return {"answer": answer}
