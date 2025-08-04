import torch
torch.classes.__path__ = []  # Fix for Streamlit-PyTorch conflict
import os
import sys
import time
import streamlit as st
import pandas as pd
import re
import subprocess
from document_parser import extract_text_from_pdf
from embed_store import (
    embed_and_store,
    load_documents_and_index,
    get_company_from_filename
)
from langchain.docstore.document import Document
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

st.set_page_config(page_title="Finance AI Assistant")
st.title("📊 Finance Portfolio AI Assistant")

# --- Session State for Chat ---
###if "chat_history" not in st.session_state:
    ###st.session_state.chat_history = []
# --- Session State Initialization ---
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "batch_process" not in st.session_state:
    st.session_state.batch_process = None
if "batch_running" not in st.session_state:
    st.session_state.batch_running = False

''' 
# --- Sidebar Navigation ---
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Home", "Portfolio", "PESTEL Analysis"])


# --- Batch Processing UI ---
st.sidebar.header("Batch Processing")
batch_dir = st.sidebar.text_input("Batch Directory", "data/batch_docs")

if st.sidebar.button("🚀 Train System"):
    with st.spinner("Training in progress..."):
        # Launch background processor
        process = subprocess.Popen(
            ["python", "batch_processor.py", batch_dir],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        st.session_state.batch_process = process
    st.info("Training started in background. Check terminal for progress.")

# Display training status
if "batch_process" in st.session_state:
    process = st.session_state.batch_process
    if process.poll() is None:
        st.warning("Training in progress...")
    else:
        stdout, stderr = process.communicate()
        if process.returncode == 0:
            st.success("✅ Training completed successfully!")
            st.code(stdout.decode(), language="bash")
        else:
            st.error("❌ Training failed")
            st.code(stderr.decode(), language="bash")
        del st.session_state.batch_process

# --- Home Page ---
if page == "Home":
    st.header("Welcome to the Finance Portfolio AI Assistant")
    st.markdown(
        """
        - Upload and analyze your financial documents.
        - Summarize and compare reports.
        - Ask finance-related questions.
        - Run PESTEL analysis for your portfolio.
        """
    )
'''
# --- Sidebar Navigation ---
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Home", "Portfolio", "PESTEL Analysis"])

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

# --- Home Page ---
if page == "Home":
    st.header("Welcome to the Finance Portfolio AI Assistant")
    st.markdown("""
    - Upload and analyze financial documents
    - Batch-train on multiple reports
    - Compare company performance
    - Generate PESTEL analyses
    """)
    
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
    st.header("Portfolio Management")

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

    # --- Compare Two Documents in Sidebar ---
    st.sidebar.markdown("---")
    st.sidebar.header("Compare Two Documents")
    compare_files = st.sidebar.file_uploader(
        "Select two PDFs to compare", type=["pdf"], accept_multiple_files=True, key="compare"
    )
    if compare_files and len(compare_files) == 2:
        texts = [extract_text_from_pdf(f) for f in compare_files]
        prompt = f"""Compare the following two financial documents. Highlight key differences and similarities in performance, revenue, and any notable trends.

Document 1:
{texts[0][:4000]}

Document 2:
{texts[1][:4000]}
"""
        response = openai_client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are a financial analyst."},
                {"role": "user", "content": prompt}
            ]
        )
        st.subheader("Comparison Analysis:")
        st.write(response.choices[0].message.content.strip())

    # --- Load index and documents for Q&A ---
    try:
        index, documents = load_documents_and_index()
    except FileNotFoundError:
        st.warning("Please upload and embed documents first.")
        index, documents = None, None

    # --- Enhanced Summarization ---
    st.header("Document Summarization")
    if uploaded_files:
        for uploaded_file in uploaded_files:
            file_path = f"data/user_docs/{uploaded_file.name}"
            raw_text = extract_text_from_pdf(file_path)
            
            if st.button(f"Analyze {uploaded_file.name}"):
                enhanced_prompt = f"""You are a senior financial analyst. Analyze the following financial report and provide the following sections:

1. **Consolidated Financial Snapshot (Latest FY):**
   - Revenue
   - EBITDA
   - PAT
   - Net Worth
   - Net Block (Assets)
   - Total Debt
   - Debt + Long-term Liabilities
   - Current Ratio
   - Quick Ratio
   (If any data is missing, write: "Data not available")

2. **Operational Capacity & Infrastructure:**
   - Number of offices
   - Number of employees
   - Manufacturing facilities and other infrastructure details

3. **Key Observations:**
   - Year-on-year revenue trend, and comment on increases/decreases
   - Gross margin changes and their impact on outlook
   - PAT changes and their impact
   - Any information about receivables, payables, working capital, etc.

4. **Product Portfolio & Market Details:**
   - Key products/services
   - Major customers
   - Collaborations/partnerships
   - Market share and expansion plans... If any section's data is not present, state "Data not available". After all sections, ask: "Let me know if you want a one-pager or a pitch deck summary."

Here is the document content:
\"\"\"
{raw_text[:6000]}
\"\"\"
"""
                response = openai_client.chat.completions.create(
                    model="gpt-3.5-turbo",
                    messages=[
                        {"role": "system", "content": "You are a chartered financial analyst."},
                        {"role": "user", "content": enhanced_prompt}
                    ]
                )
                st.session_state.current_analysis = response.choices[0].message.content.strip()
                st.session_state.current_file = uploaded_file.name

    # Display analysis and format options
    if 'current_analysis' in st.session_state:
        st.subheader(f"Analysis of {st.session_state.current_file}")
        st.write(st.session_state.current_analysis)

        format_choice = st.radio(
            "Select output format:",
            ("One-Pager", "Pitch Deck"),
            index=None
        )
        if format_choice:
            format_prompt = f"Create {'a one-page executive summary' if format_choice == 'One-Pager' else 'a 10-slide pitch deck'} based on this analysis: {st.session_state.current_analysis}"
            formatted_response = openai_client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a financial communications expert."},
                    {"role": "user", "content": format_prompt}
                ]
            )
            st.subheader(f"{format_choice} Format")
            st.write(formatted_response.choices[0].message.content.strip())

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
    st.header("PESTEL Analysis for Your Portfolio")

    # Automatically read the fixed portfolio file
    portfolio_path = "stocks.csv"
    if os.path.exists(portfolio_path):
        portfolio_df = pd.read_csv(portfolio_path)
        st.write("Your Portfolio:")
        st.dataframe(portfolio_df)
    else:
        st.warning("Portfolio file 'stocks.csv' not found in the app directory.")
        portfolio_df = None

    run_pestel = st.button("Run Latest PESTEL Analysis", key="pestel_run")

    if run_pestel and portfolio_df is not None:
        # For each stock, get latest news/social data (mocked here)
        def get_external_data(stock):
            # TODO: Replace with real API calls to news/social media for production use
            return f"Latest news and social sentiment for {stock} from news and social media sources."

        def generate_pestel(stock, news_text):
            prompt = f"""
You are a strategic business analyst. Based on the following recent news and social media data about {stock}, provide a detailed PESTEL analysis (Political, Economic, Social, Technological, Environmental, Legal). For each factor, give 3-5 bullet points. Then, assign an alert color (Green/Yellow/Red) with a one-line explanation and actionable advice for a portfolio manager.

Data:
{news_text}

Return your answer in this format:
PESTEL Analysis:
Political:
- ...
Economic:
- ...
Social:
- ...
Technological:
- ...
Environmental:
- ...
Legal:
- ...
Alert: <Green/Yellow/Red>
Advice: <one-line advice>
"""
            response = openai_client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a strategic business analyst."},
                    {"role": "user", "content": prompt}
                ]
            )
            output = response.choices[0].message.content.strip()
            # Parse Alert and Advice from output
            alert_match = re.search(r"Alert\s*:\s*(Green|Yellow|Red)", output, re.IGNORECASE)
            advice_match = re.search(r"Advice\s*:\s*(.+)", output)
            alert = alert_match.group(1).capitalize() if alert_match else "Green"
            advice = advice_match.group(1).strip() if advice_match else "No advice found."
            return {
                "PESTEL": output,
                "Alert": alert,
                "Advice": advice
            }

        pestel_results = []
        for _, row in portfolio_df.iterrows():
            stock = row['Stock']
            news_text = get_external_data(stock)
            result = generate_pestel(stock, news_text)
            pestel_results.append({
                "Stock": stock,
                "Alert": result["Alert"],
                "Advice": result["Advice"],
                "PESTEL": result["PESTEL"]
            })

        # Display results
        for res in pestel_results:
            color_emoji = {
                "Green": "🟢",
                "Yellow": "🟡",
                "Red": "🔴"
            }.get(res["Alert"], "🟢")
            st.markdown(f"### {res['Stock']}")
            st.markdown(f"**Alert:** {color_emoji} {res['Alert']}")
            st.markdown(f"**Advice:** {res['Advice']}")
            st.expander("PESTEL Analysis").markdown(res["PESTEL"])
# --- Background Process Monitoring ---
if st.session_state.batch_running and st.session_state.batch_process:
    process = st.session_state.batch_process
    if process.poll() is not None:  # Process finished
        stdout, stderr = process.communicate()
        if process.returncode == 0:
            st.toast("✅ Training completed successfully!")
        else:
            st.error(f"❌ Training failed: {stderr}")
        st.session_state.batch_running = False
        st.session_state.batch_process = None
        st.experimental_rerun()

# --- Resource Optimization ---
st.sidebar.markdown("---")
st.sidebar.info("""
**System Tips:**
- Place documents in `data/batch_docs` before training
- Processing 100 files takes ~45-90 minutes
- Check `data/batch_processing.log` for details
""")
