import streamlit as st
import os
import tempfile
from rag_core import process_pdf, get_rag_chain, get_db_data

st.set_page_config(page_title="Investment RAG System", page_icon="📈", layout="wide")

st.title("📈 Investment Analysis RAG System")
st.markdown("Upload your investment textbook and query the database to get accurate answers based exclusively on the source material.")

# Create tabs
tab1, tab2 = st.tabs(["💬 RAG Chat & Upload", "🗄️ Database Console (Verification)"])

with tab1:
    if "pdf_processed" not in st.session_state:
        st.session_state.pdf_processed = False

    st.header("1. System Initialization")
    uploaded_file = st.file_uploader("Upload Investment Textbook (PDF)", type="pdf")
    
    if uploaded_file is not None:
        if st.button("Process & Embed Document"):
            with st.spinner("Processing PDF, Chunking text, and Generating Embeddings..."):
                # Save uploaded file to temp location
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_path = tmp_file.name
                
                try:
                    num_chunks = process_pdf(tmp_path)
                    st.session_state.pdf_processed = True
                    st.success(f"Successfully processed PDF into {num_chunks} chunks and stored in ChromaDB!")
                except Exception as e:
                    st.error(f"Error processing PDF: {e}")
                finally:
                    os.unlink(tmp_path)
    
    if st.session_state.pdf_processed:
        st.divider()
        
        st.header("3. Live Querying")
        st.info("Test the system using the mandatory queries:")
        
        mandatory_queries = [
            "how to deal with brokerage houses?",
            "what is theory of diversification?",
            "how to become intelligent investor?",
            "how to do business valuation?",
            "what is putting all eggs in one basket analogy?"
        ]
        
        selected_query = st.selectbox("Select a Mandatory Query or type your own below:", ["-- Custom Query --"] + mandatory_queries)
        
        user_query = st.text_input("Enter your question:", value=selected_query if selected_query != "-- Custom Query --" else "")
        
        if st.button("Generate Answer"):
            if not user_query:
                st.warning("Please enter a query.")
            else:
                with st.spinner("Retrieving context and generating answer..."):
                    try:
                        rag_chain = get_rag_chain()
                        response = rag_chain.invoke({"input": user_query})
                        
                        st.markdown("### Answer")
                        st.write(response["answer"])
                        
                        with st.expander("View Retrieved Context (Source Text)"):
                            for i, doc in enumerate(response["context"]):
                                st.markdown(f"**Chunk {i+1}:**")
                                st.write(doc.page_content)
                                st.divider()
                    except Exception as e:
                        st.error(f"Error generating answer: {e}")
    else:
        st.divider()
        st.info("👆 Please upload and process a PDF document above to unlock the Live Querying feature.")

with tab2:
    st.header("2. Backend Verification")
    st.markdown("This section allows you to inspect the local vector database (ChromaDB) to verify the generated text chunks and their corresponding vector embeddings.")
    
    num_chunks_to_show = st.slider("Select number of chunks to display:", min_value=1, max_value=15, value=5)
    
    if st.button("Fetch Database Records"):
        with st.spinner("Retrieving records from ChromaDB..."):
            db_data = get_db_data(limit=num_chunks_to_show)
            
            if db_data is None:
                st.warning("Database not found. Please upload and process a PDF first.")
            elif not db_data["ids"]:
                st.warning("Database is empty.")
            else:
                st.success(f"Successfully retrieved {len(db_data['ids'])} records for verification.")
                
                for i in range(len(db_data['ids'])):
                    st.markdown(f"### Record {i+1}")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.subheader("Text Chunk")
                        st.text_area("Chunk Content", db_data["documents"][i], height=200, key=f"text_{i}")
                        st.json(db_data["metadatas"][i])
                        
                    with col2:
                        st.subheader("Vector Embedding")
                        embedding = db_data["embeddings"][i]
                        st.write(f"**Dimensions:** {len(embedding)}")
                        # Show first 10 and last 10 elements of the vector for display purposes
                        embedding_list = embedding.tolist() if hasattr(embedding, "tolist") else list(embedding)
                        display_vector = embedding_list[:10] + ["..."] + embedding_list[-10:]
                        st.json(display_vector)
                    
                    st.divider()
