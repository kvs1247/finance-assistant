import torch
torch.classes.__path__ = []  # Critical Streamlit-PyTorch compatibility fix
import os
import sys
import subprocess
import streamlit as st
import time
import pandas as pd
import re
import logging
from sentence_transformers import SentenceTransformer 
from document_parser import extract_text_from_pdf
from embed_store import embed_and_store, load_documents_and_index, get_company_from_filename
from scoring_engine import compute_sentiment_score, compute_policy_score, compute_document_score, compute_overall_score, generate_recommendation
from sector_analyzer import get_company_sector, fetch_sector_news, gpt4_policy_analysis
from sentiment_analyzer import fetch_company_news, analyze_sentiment, save_sentiment_data, load_last_sentiment
from langchain.docstore.document import Document
from openai import OpenAI
from dotenv import load_dotenv

# Initialize embedding model globally
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filename='data/app_processing.log'
)
logger = logging.getLogger()

load_dotenv()
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Initialize Streamlit app
st.set_page_config(page_title="Finance AI Assistant", layout="wide")
st.title("📊 Finance Portfolio AI Assistant")

# --- Session State Initialization ---
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "batch_process" not in st.session_state:
    st.session_state.batch_process = None
if "batch_running" not in st.session_state:
    st.session_state.batch_running = False
if "documents" not in st.session_state:
    st.session_state.documents = []
if "faiss_index" not in st.session_state:
    st.session_state.faiss_index = None
if "current_analysis" not in st.session_state:
    st.session_state.current_analysis = None
if "current_file" not in st.session_state:
    st.session_state.current_file = None
if "formatted_output" not in st.session_state:
    st.session_state.formatted_output = None

# --- Helper Functions ---
def load_rag_components():
    """Load FAISS index and documents from storage"""
    try:
        st.session_state.faiss_index, st.session_state.documents = load_documents_and_index()
        st.toast("✅ RAG components loaded successfully!")
        return True
    except Exception as e:
        st.error(f"Failed to load RAG components: {str(e)}")
        return False

def process_uploaded_file(file):
    """Handle a single uploaded file"""
    try:
        # Save to temporary location
        file_path = f"data/temp/{file.name}"
        with open(file_path, "wb") as f:
            f.write(file.getbuffer())
        
        # Extract and process
        raw_text = extract_text_from_pdf(file_path)
        text_chunks = raw_text.split("\n\n")
        company = get_company_from_filename(file.name)
        documents = [
            Document(page_content=chunk, metadata={"company": company})
            for chunk in text_chunks if chunk.strip()
        ]
        
        # Embed and store
        if embed_and_store(text_chunks, documents):
            st.success(f"✅ Processed {file.name}")
            # Reload components after update
            load_rag_components()
        else:
            st.error(f"❌ Failed to embed {file.name}")
        
        # Cleanup
        os.remove(file_path)
    except Exception as e:
        st.error(f"Error processing {file.name}: {str(e)}")

# --- Sidebar Navigation ---
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Home", "Portfolio", "PESTEL Analysis", "Compare Financials"])

# --- Batch Processing UI ---
st.sidebar.header("🚀 Batch Training")
batch_dir = st.sidebar.text_input("Training Directory", "data/batch_docs")

# Start/Stop Training Controls
if st.sidebar.button("Start Training") and not st.session_state.batch_running:
    if os.path.exists(batch_dir):
        try:
            process = subprocess.Popen(
                [sys.executable, "batch_processor.py", batch_dir],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )
            st.session_state.batch_process = process
            st.session_state.batch_running = True
            st.sidebar.success("Training started in background!")
        except Exception as e:
            st.sidebar.error(f"Failed to start training: {str(e)}")
    else:
        st.sidebar.warning("Training directory doesn't exist")

if st.sidebar.button("Stop Training") and st.session_state.batch_running:
    if st.session_state.batch_process:
        st.session_state.batch_process.terminate()
    st.session_state.batch_running = False
    st.sidebar.warning("Training stopped")

# Training Status Panel
st.sidebar.markdown("### Training Status")
if st.session_state.batch_running:
    st.sidebar.success("▶️ Training in progress")
    if st.sidebar.button("View Live Logs"):
        st.session_state.show_logs = True
else:
    st.sidebar.info("⏸️ No active training")

# Load RAG Components Button
st.sidebar.header("RAG Management")
if st.sidebar.button("🔄 Reload RAG Components"):
    load_rag_components()

# --- Home Page ---
if page == "Home":
    st.header("Welcome to the Finance Portfolio AI Assistant")
    st.markdown("""
    - Upload and analyze financial documents
    - Batch-train on multiple reports
    - Compare company performance
    - Generate PESTEL analyses
    """)
    
    # Document Upload Section
    st.subheader("Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload financial documents (PDF)", 
        type=["pdf"],
        accept_multiple_files=True
    )
    
    if uploaded_files:
        for file in uploaded_files:
            with st.spinner(f"Processing {file.name}..."):
                process_uploaded_file(file)
    
    # Training Log Display
    if st.session_state.get("show_logs", False):
        st.subheader("Training Logs")
        log_path = "data/batch_processing.log"
        if os.path.exists(log_path):
            with open(log_path, "r") as f:
                logs = f.read()
            st.code(logs[-5000:], language="log")  # Show last 5k chars
        else:
            st.warning("No logs available yet")

# --- Portfolio Page ---
elif page == "Portfolio":
    st.header("Portfolio Analysis")
    
    # Initialize RAG components if not loaded
    if not st.session_state.get("faiss_index"):
        load_rag_components()
    
    # --- DOCUMENT SUMMARIZER ---
    st.subheader("Document Summarizer")
    if st.session_state.documents:
        # Get unique companies from documents
        companies = list(set([doc.metadata["company"] for doc in st.session_state.documents]))
        selected_company = st.selectbox("Select a Document to summarize", companies)
        
        if st.button("Generate Summary"):
            try:
                # Retrieve all documents for selected company
                company_docs = [doc for doc in st.session_state.documents 
                               if doc.metadata.get("company") == selected_company]
                
                # Combine document chunks
                full_text = "\n".join([doc.page_content for doc in company_docs])
                
                # Generate summary using LLM
                summary_prompt = f"""
                Create a comprehensive financial summary for {selected_company} including:
                1. Key financial metrics (Revenue, EBITDA, PAT, Debt)
                2. Operational highlights
                3. Major risks and opportunities
                4. Investment outlook
                
                Use this document context:
                {full_text[:6000]}
                """
                
                response = openai_client.chat.completions.create(
                    model="gpt-3.5-turbo",
                    messages=[
                        {"role": "system", "content": "You are a senior financial analyst."},
                        {"role": "user", "content": summary_prompt}
                    ]
                )
                summary = response.choices[0].message.content
                st.session_state.current_analysis = summary
                st.session_state.current_file = selected_company
                st.success("Summary generated!")
            except Exception as e:
                st.error(f"Summarization failed: {str(e)}")
    
    # Display generated summary and format options
    if st.session_state.current_analysis:
        st.subheader(f"Summary for {st.session_state.current_file}")
        st.write(st.session_state.current_analysis)
        
        # --- FORMAT OPTIONS ---
        st.markdown("---")
        st.subheader("Format Options")
        format_choice = st.radio(
            "Convert summary to:",
            ("One-Page Document", "Pitch Deck"),
            index=None
        )
        
        if st.button("Generate Format") and format_choice:
            try:
                # Create format-specific prompt
                if format_choice == "One-Page Document":
                    format_prompt = f"""
                    Convert this financial summary into a professional one-page executive summary:
                    {st.session_state.current_analysis}
                    
                    Structure with:
                    - Company overview
                    - Financial highlights
                    - Key metrics
                    - Investment thesis
                    - Risk assessment
                    """
                else:  # Pitch Deck
                    format_prompt = f"""
                    Create a 10-slide pitch deck based on this financial summary:
                    {st.session_state.current_analysis}
                    
                    Slide structure:
                    1. Title slide (company name, tagline)
                    2. Problem statement
                    3. Solution/Value proposition
                    4. Market opportunity
                    5. Business model
                    6. Financial highlights
                    7. Competitive landscape
                    8. Management team
                    9. Investment ask
                    10. Contact information
                    """
                
                # Generate formatted output
                response = openai_client.chat.completions.create(
                    model="gpt-4-turbo",
                    messages=[
                        {"role": "system", "content": "You are a financial communications expert."},
                        {"role": "user", "content": format_prompt}
                    ]
                )
                st.session_state.formatted_output = response.choices[0].message.content
                st.success(f"{format_choice} generated!")
            except Exception as e:
                st.error(f"Format conversion failed: {str(e)}")
        
        # Display formatted output
        if st.session_state.formatted_output:
            st.subheader(f"{format_choice} Output")
            st.write(st.session_state.formatted_output)
    
    # --- Multi-document Upload ---
    st.sidebar.header("Upload your financial documents")
    uploaded_files = st.sidebar.file_uploader(
        "Upload PDF(s)", type=["pdf"], accept_multiple_files=True
    )

    # --- Display all uploaded files ---
    st.sidebar.markdown("### Uploaded Files")
    user_docs_folder = "data/user_docs"
    if os.path.exists(user_docs_folder):
        uploaded_filenames = os.listdir(user_docs_folder)
        if uploaded_filenames:
            for filename in sorted(uploaded_filenames):
                st.sidebar.write(f"- {filename}")
        else:
            st.sidebar.info("No files uploaded yet.")
    else:
        st.sidebar.info("No files uploaded yet.")

    all_documents = []

    if uploaded_files:
        os.makedirs("data/user_docs", exist_ok=True)
        for uploaded_file in uploaded_files:
            file_path = f"data/user_docs/{uploaded_file.name}"
            with open(file_path, "wb") as f:
                f.write(uploaded_file.read())
            st.sidebar.success(f"File {uploaded_file.name} saved!")

            # Step 1: Extract text
            raw_text = extract_text_from_pdf(file_path)
            # Step 2: Chunk text and create Document objects with company metadata
            text_chunks = raw_text.split("\n\n")
            company = get_company_from_filename(uploaded_file.name)
            documents = [
                Document(page_content=chunk, metadata={"company": company})
                for chunk in text_chunks if chunk.strip()
            ]
            all_documents.extend(documents)
            # Step 3: Embed and store
            embed_and_store(text_chunks, documents)

        st.success("✅ All files processed and embedded.")

# --- Load index and documents for Q&A ---
    try:
        index, documents = load_documents_and_index()
    except FileNotFoundError:
        st.warning("Please upload and embed documents first.")
        index, documents = None, None
    # --- Company-specific Query ---
    if documents:
        company_names = sorted(list(set(doc.metadata.get("company", "Unknown") for doc in documents)))
        selected_company = st.selectbox("Filter by company for Q&A", ["All"] + company_names)
        if selected_company != "All":
            filtered_docs = [doc for doc in documents if doc.metadata.get("company") == selected_company]
        else:
            filtered_docs = documents
    else:
        filtered_docs = []

     # --- Chat Interface with Memory ---
    st.header("Ask a Question")
    with st.container():
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.markdown(f"**You:** {msg['content']}")
            else:
                st.markdown(f"**AI:** {msg['content']}")

    query = st.text_input("Type your question:", key="user_input")
    send_clicked = st.button("Send")

    if send_clicked and query and index and filtered_docs:
        from rag_pipeline import answer_query
        st.session_state.chat_history.append({"role": "user", "content": query})
        response = answer_query(query, index, filtered_docs, openai_client)
        st.session_state.chat_history.append({"role": "assistant", "content": response})
        st.rerun()


# --- PESTEL Analysis Page ---
elif page == "PESTEL Analysis":
    st.header("News-Driven PESTEL Analysis")
    
    # Initialize RAG components if not loaded
    if not st.session_state.get("faiss_index"):
        load_rag_components()
    
    # Load company list from stocks.csv
    try:
        stocks_df = pd.read_csv("stocks.csv")
        companies = stocks_df['Company'].tolist()
    except:
        st.error("Error loading stocks.csv")
        companies = []
    
    # Add companies from uploaded documents
    if st.session_state.documents:
        doc_companies = list(set([doc.metadata["company"] for doc in st.session_state.documents]))
        companies = list(set(companies + doc_companies))
    
    if not companies:
        st.warning("No companies available. Add companies to stocks.csv or upload documents.")
        st.stop()
    
    selected_company = st.selectbox("Select company", companies)
    
    # Analysis Parameters
    analysis_depth = st.slider("Analysis Depth", 1, 5, 3)
    include_recommendations = st.checkbox("Include Investment Recommendations", True)
    
    if st.button("Run Comprehensive Analysis"):
        with st.spinner("Analyzing company and sector data..."):
            # 1. Fetch company news
            company_news = fetch_company_news(selected_company)
            
            # 2. Analyze sentiment
            sentiment_df = analyze_sentiment(company_news) if company_news else None
            
            # 3. Get document context if available
            document_context = ""
            if st.session_state.documents:
                company_docs = [doc for doc in st.session_state.documents 
                               if doc.metadata.get("company") == selected_company]
                if company_docs:
                    document_context = "\n".join([doc.page_content for doc in company_docs])[:2000]
            
            # 4. Get sector and analyze policy
            sector = get_company_sector(selected_company, stocks_df)
            sector_news = fetch_sector_news(sector) if sector else None
            policy_result = gpt4_policy_analysis(sector, sector_news) if sector_news else None
            
            # 5. Generate PESTEL analysis with document context
            pestel_prompt = f"""
            Create a comprehensive PESTEL analysis for {selected_company} considering:
            - Political factors
            - Economic factors
            - Social factors
            - Technological factors
            - Environmental factors
            - Legal factors
            
            Incorporate these additional insights:
            {f"Company news sentiment: {sentiment_df['overall_sentiment'].value_counts().to_dict() if sentiment_df is not None else 'No news available'}"}
            {f"Sector policy changes: {policy_result.get('policy_changes', []) if policy_result else 'No policy data'}"}
            {f"Document context: {document_context}" if document_context else ""}
            
            Depth level: {analysis_depth}/5
            {"Include strategic recommendations" if include_recommendations else ""}
            """
            
            # Get analysis from LLM
            response = openai_client.chat.completions.create(
                model="gpt-4-turbo",
                messages=[
                    {"role": "system", "content": "You are a strategic business analyst."},
                    {"role": "user", "content": pestel_prompt}
                ]
            )
            pestel_analysis = response.choices[0].message.content
            
            # 6. Display results
            st.subheader(f"PESTEL Analysis for {selected_company}")
            st.markdown(pestel_analysis)
            
            # 7. Compute scores and generate recommendation
            if sentiment_df is not None or policy_result:
                # Compute scores
                sentiment_score = compute_sentiment_score(sentiment_df) if sentiment_df is not None else 0.5
                policy_score = compute_policy_score(policy_result) if policy_result is not None else 0.5
                doc_score = compute_document_score(document_context) if document_context else None
                
                overall_score = compute_overall_score(
                    sentiment_score, 
                    policy_score, 
                    doc_score
                )
                
                # Generate recommendation
                action, explanation = generate_recommendation(overall_score)
                
                # Display scoring results
                st.subheader("Quantitative Analysis")
                col1, col2, col3 = st.columns(3)
                col1.metric("Sentiment Score", f"{sentiment_score:.2f}/1.0")
                col2.metric("Policy Score", f"{policy_score:.2f}/1.0" if policy_result else "N/A")
                col3.metric("Overall Score", f"{overall_score:.2f}/1.0")
                
                # Display recommendation
                st.subheader("Investment Recommendation")
                if action == "BUY":
                    st.success(f"🚀 {action}: {explanation}")
                elif action == "SELL":
                    st.error(f"💥 {action}: {explanation}")
                else:
                    st.info(f"🤝 {action}: {explanation}")
                
                # Visual score indicator
                st.progress(overall_score)
            
            # 8. Display detailed analysis
            if sentiment_df is not None:
                st.subheader("News Sentiment Analysis")
                st.dataframe(sentiment_df[['title', 'publisher', 'date', 'overall_sentiment']])
            
            if policy_result:
                st.subheader("Sector Policy Analysis")
                st.json(policy_result)
            
            # 9. Save current scan
            if sentiment_df is not None:
                save_sentiment_data(selected_company, sentiment_df)
            st.success("Analysis completed!")

# --- Compare Financials Page ---
elif page == "Compare Financials":
        # --- DOCUMENT COMPARISON ---
    st.subheader("Compare Two Documents")
    compare_files = st.file_uploader(
        "Select two PDFs to compare", 
        type=["pdf"], 
        accept_multiple_files=True
    )
    
    if compare_files and len(compare_files) == 2:
        with st.spinner("Comparing documents..."):
            try:
                # Extract text from both files
                texts = []
                for file in compare_files:
                    file_path = f"data/temp/{file.name}"
                    with open(file_path, "wb") as f:
                        f.write(file.getbuffer())
                    texts.append(extract_text_from_pdf(file_path))
                    os.remove(file_path)
                
                # Generate comparison
                comparison_prompt = f"""
                Compare these two financial documents:
                
                Document 1:
                {texts[0][:3000]}
                
                Document 2:
                {texts[1][:3000]}
                
                Analyze key differences in:
                - Financial performance
                - Risk factors
                - Strategic positioning
                - Investment potential
                """
                
                response = openai_client.chat.completions.create(
                    model="gpt-4-turbo",
                    messages=[
                        {"role": "system", "content": "You are a comparative financial analyst."},
                        {"role": "user", "content": comparison_prompt}
                    ]
                )
                st.write(response.choices[0].message.content)
            except Exception as e:
                st.error(f"Comparison failed: {str(e)}")
# --- Background Process Monitoring ---
if st.session_state.batch_running and st.session_state.batch_process:
    process = st.session_state.batch_process
    if process.poll() is not None:  # Process finished
        stdout, stderr = process.communicate()
        if process.returncode == 0:
            st.toast("✅ Training completed successfully!")
            # Reload components after training
            load_rag_components()
        else:
            st.error(f"❌ Training failed: {stderr}")
        st.session_state.batch_running = False
        st.session_state.batch_process = None
        st.rerun()

# --- Resource Optimization ---
st.sidebar.markdown("---")
st.sidebar.info("""
**System Tips:**
- Place documents in data/batch_docs before training
- Processing 100 files takes ~45-90 minutes
- Check `data/batch_processing.log` for details
- Reload RAG components after training
""")
