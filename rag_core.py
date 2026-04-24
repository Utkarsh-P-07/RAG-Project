import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()

CHROMA_PATH = "chroma_db"

def process_pdf(file_path):
    """Processes a PDF file, splits it into chunks, and saves to ChromaDB."""
    # Load PDF
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    
    # Split text
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)
    
    # Initialize Local Embeddings (Free, no API key needed)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # Create and save ChromaDB
    vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings, persist_directory=CHROMA_PATH)
    
    return len(splits)

def get_rag_chain():
    """Returns a Langchain retrieval chain connected to the existing ChromaDB."""
    # Load existing vectorstore
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
    
    # Initialize Groq LLM
    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.1)
    
    # Define prompt
    system_prompt = (
        "You are an expert investment analyst and assistant. "
        "Use the following pieces of retrieved context from the provided textbook to answer the user's question accurately. "
        "If you don't know the answer based on the context, state clearly that the answer is not found in the source text. "
        "Do not hallucinate external information outside of the provided context.\n\n"
        "Context:\n"
        "{context}"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)
    
    return rag_chain

def get_db_data(limit=10):
    """Fetches chunks and embeddings from the Chroma vector database for verification."""
    if not os.path.exists(CHROMA_PATH):
        return None
        
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)
    
    # Get database items including embeddings
    # Chroma's get() method allows fetching embeddings if included
    db_data = vectorstore.get(include=["documents", "metadatas", "embeddings"], limit=limit)
    
    return db_data
