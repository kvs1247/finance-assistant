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
import concurrent.futures
import nsetools
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from document_parser import extract_text_from_pdf
from embed_store import embed_and_store, load_documents_and_index, get_company_from_filename
from scoring_engine import compute_sentiment_score, compute_policy_score, generate_recommendation
from sector_analyzer import get_company_sector, fetch_sector_news, gpt4_policy_analysis
from sentiment_analyzer import fetch_company_news, analyze_sentiment, save_sentiment_data, load_last_sentiment
from langchain.docstore.document import Document
from openai import OpenAI
from dotenv import load_dotenv
from global_indices import index_map,load_sector_map,get_constituents,fetch_movers_and_sectors,generate_insight,fetch_index_chart
from Penny_stock_screener import get_penny_stocks
from Penny_final_recommender import compute_final_score
import yfinance as yf
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
# Initialize OpenAI client


from dotenv import load_dotenv
load_dotenv()
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
openai_api_key= OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

#--- Session State Initialization ---#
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
if "pestel_results" not in st.session_state:
    st.session_state.pestel_results = None

st.set_page_config(page_title="Finance AI Assistant")
st.title("📊 Finance Portfolio AI Assistant")

# --- Sidebar Navigation ---
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Home", "Portfolio", "PESTEL Analysis", "Global Indices", "Penny Stocks"])

# --- Home Page ---
if page == "Home":
    st.header("Welcome to the Finance Portfolio AI Assistant")
    st.markdown("""
    - Upload and analyze your financial documents.
    - Summarize and compare reports.
    - Ask finance-related questions.
    - Run PESTEL analysis for your portfolio.
    """)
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
                enhanced_prompt = f"""You are a senior financial analyst.
Analyze the following financial report and provide the following sections:
Create a comprehensive financial summary including:
1. Key financial metrics (Revenue, EBITDA, PAT, Debt)
2. Operational highlights
3. Plant capacities, Locations Headcount
4. Major risks and opportunities
5. Investment outlook
Use this document context:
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

    # --- NEW: Format Selection and Output (your provided code, improved) ---
    if st.session_state.get("current_analysis") and st.session_state.get("current_file"):
        st.subheader(f"Analysis of {st.session_state.current_file}")
        st.success(f"File analyzed: {st.session_state.current_file}")
        st.write(st.session_state.current_analysis)

        format_choice = st.radio(
            "Select output format:",
            ("One-Pager", "Pitch Deck"),
            index=None
        )

        if format_choice:
            format_prompt = (
                "Create a one-page executive summary based on this analysis: "
                if format_choice == "One-Pager"
                else "Create a 10-slide pitch deck based on this analysis: "
            )
            format_prompt += st.session_state.current_analysis

            formatted_response = openai_client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a financial communications expert."},
                    {"role": "user", "content": format_prompt}
                ]
            )

            st.subheader(f"{format_choice} Format")
            st.write(formatted_response.choices[0].message.content.strip())
    else:
        st.info("Please upload a file and click Analyze to generate output.")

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
    
    # Load company list from stocks.csv
    try:
        stocks_df = pd.read_csv("stocks.csv")
        companies = stocks_df['Company'].tolist()
    except:
        st.error("Error loading stocks.csv")
        companies = []
    
    # Portfolio-wide analysis
    st.subheader("Full Portfolio Analysis")
    
    if st.button("Run Portfolio-wide PESTEL Analysis"):
        st.session_state.batch_running = True
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        results = []
        total_companies = len(stocks_df)
        
        for idx, row in enumerate(stocks_df.itertuples(), 1):
            company = row.Company
            ticker = row.Ticker
            sector = row.Sector
            
            status_text.text(f"Analyzing {company} ({idx}/{total_companies})...")
            progress_bar.progress(idx/total_companies)
            
            # Fetch and analyze company news
            company_news = fetch_company_news(ticker)
            sentiment_df = analyze_sentiment(company_news) if company_news else pd.DataFrame()
            sentiment_score = compute_sentiment_score(sentiment_df)
            
            # Fetch sector news and perform PESTEL analysis
            sector_news = fetch_sector_news(sector)
            pestel_analysis = gpt4_policy_analysis(sector, sector_news) if sector_news else {}
            policy_score = compute_policy_score(pestel_analysis)
            
            # Calculate combined score [-1, 1]
            combined_score = (sentiment_score * 0.6) + (policy_score * 0.4)
            
            # Generate recommendation with icons
            action, advice = generate_recommendation(combined_score)
            
            results.append({
                "Company": company,
                "Ticker": ticker,
                "Sector": sector,
                "Sentiment": f"{sentiment_score:.2f}",
                "Policy": f"{policy_score:.2f}",
                "Combined": f"{combined_score:.2f}",
                "Recommendation": advice,
                "Action": action
            })
        
        st.session_state.pestel_results = pd.DataFrame(results)
        st.session_state.batch_running = False
    
    # Display results
    if st.session_state.pestel_results is not None:
        st.subheader("Analysis Results")
        
        # Apply color formatting
        def color_cell(val):
            if "🟢" in val:
                return 'background-color: #d4f7d4'  # Light green
            elif "🔴" in val:
                return 'background-color: #ffd4d4'  # Light red
            elif "🟠" in val:
                return 'background-color: #fff0d4'  # Light orange
            return ''
        
        styled_df = st.session_state.pestel_results.style.applymap(
            color_cell, 
            subset=['Recommendation']
        )
        st.dataframe(styled_df)
        
        # Export results
        csv = st.session_state.pestel_results.to_csv(index=False)
        st.download_button(
            label="Download Full Analysis",
            data=csv,
            file_name='portfolio_pestel_analysis.csv',
            mime='text/csv'
        )
    
    # Individual company analysis (optional)
    st.subheader("Individual Company Analysis")
    selected_company = st.selectbox("Select a company for detailed analysis", companies)
    
    if selected_company:
        row = stocks_df[stocks_df['Company'] == selected_company].iloc[0]
        company = row['Company']
        ticker = row['Ticker']
        sector = row['Sector']
        
        if st.button(f"Analyze {company}"):
            with st.spinner(f"Analyzing {company}..."):
                # Company news analysis
                company_news = fetch_company_news(ticker)
                if company_news:
                    sentiment_df = analyze_sentiment(company_news)
                    save_sentiment_data(ticker, sentiment_df)
                    sentiment_score = compute_sentiment_score(sentiment_df)
                    
                    st.subheader("Company News Sentiment")
                    st.dataframe(sentiment_df)
                else:
                    st.warning("No company news found")
                    sentiment_score = 0.0
                
                # Sector analysis
                sector_news = fetch_sector_news(sector)
                if sector_news:
                    st.subheader("Sector News")
                    for news in sector_news[:5]:  # Show top 5
                        st.write(f"- {news['title']} ({news['date']})")
                    
                    pestel_analysis = gpt4_policy_analysis(sector, sector_news)
                    policy_score = compute_policy_score(pestel_analysis)
                    
                    st.subheader("PESTEL Analysis")
                    st.write(pestel_analysis)
                else:
                    st.warning("No sector news found")
                    policy_score = 0.0
                
                # Combined scoring [-1,1]
                combined_score = (sentiment_score * 0.6) + (policy_score * 0.4)
                action, advice = generate_recommendation(combined_score)
                
                # Display results with visual indicators
                st.subheader("Analysis Summary")
                col1, col2, col3 = st.columns(3)
                col1.metric("Sentiment Score", f"{sentiment_score:.2f}")
                col2.metric("Policy Score", f"{policy_score:.2f}")
                col3.metric("Combined Score", f"{combined_score:.2f}")
                
                if "🟢" in advice:
                    st.success(advice)
                elif "🔴" in advice:
                    st.error(advice)
                else:
                    st.warning(advice)
elif page == "Global Indices":
    st.header("🌍 Global Indices Dashboard")
    # --- Load mappings (for sector and company names, optional) ---
    sector_map, name_map = load_sector_map("stocks.csv")

    # --- Index selection ---
    selected_index = st.selectbox("Select Index", list(index_map.keys()))
    ticker = index_map[selected_index]

    # --- Show Index Chart ---
    st.subheader(f"{selected_index} - Last 5 Days")
    chart_data = fetch_index_chart(ticker, days=5)
    st.line_chart(chart_data)

    # --- Fetch and Show Movers ---
    tickers = get_constituents(selected_index)
    if tickers:
        with st.spinner("Fetching top movers and sector data..."):
            gainers, losers, sector_summary = fetch_movers_and_sectors(
                tickers, sector_map, name_map, selected_index
            )

        st.subheader("Top 10 Gainers")
        st.dataframe(gainers)

        st.subheader("Top 10 Losers")
        st.dataframe(losers)

        st.subheader("Sector Summary")
        st.dataframe(sector_summary)

        # --- AI Insight ---
        portfolio_sectors = st.session_state.get("portfolio_sectors", ["Pharma", "IT", "Infra"])
        if st.button("Generate AI Insight"):
            openai_api_key = st.secrets["OPENAI_API_KEY"]
            with st.spinner("Generating AI-powered insight..."):
                try:
                    insight = generate_insight(
                        gainers, losers, sector_summary, portfolio_sectors, openai_api_key
                    )
                    st.info(insight)
                except Exception as e:
                    st.warning(f"AI insight generation failed: {e}")
    else:
        st.warning("Constituent list for this index is not available yet.")
elif page == "Penny Stocks":
    st.header("Penny Stock Screener & Recommendations")

    st.markdown("""
    Find fundamentally and technically screened NSE penny stocks with growth potential, 
    AI-based scoring, and sentiment. 
    *Criteria*: Price < ₹20, growth, volume, sector, technicals, news.
    """)
    
    # Load and run the penny stock screener
    with st.spinner("Screening penny stocks...this may take 1–2 min if not cached"):
        from Penny_stock_screener import get_penny_stocks
        from Penny_final_recommender import compute_final_score
        from nsetools import Nse

        #openai_api_key = openai_client #st.secrets["OPENAI_API_KEY"]  # Make sure your API key is in .streamlit/secrets.toml
        nse = Nse()
        codes = nse.get_stock_codes()
        print("Returned type:", type(codes))
        print("Sample output:", str(codes)[:500])  # Show first 500 chars

        #nse = Nse()
        #symbol_list = list(nse.get_stock_codes().keys())[1:100]  # Limit for fast demo; expand as needed
        #codes = nse.get_stock_codes()
        #if not codes or not isinstance(codes, dict) or len(codes) < 2:
            #raise ValueError("Could not load NSE stock codes from nsetools. Please check your network connection or try again later.")
        #symbol_list = list(codes.keys())[1:100]
        price_filtered_symbols = []
        # Limit for demo, or set a higher value for production runs
        max_to_check = 500  # or whatever batch size our API budget allows
        for i, symbol in enumerate(codes[:max_to_check]):
            try:
                ticker = yf.Ticker(symbol + ".NS")
                price = ticker.info.get('currentPrice')
                if price is not None and price < 20:
                    price_filtered_symbols.append(symbol)
                print(f"{symbol}: {price}")
            except Exception as e:
                print(f"Error with {symbol}: {e}")
                continue

        print("\nSymbols being screened (price < ₹20):")
        print(price_filtered_symbols)
        print("Total symbols (price < 20):", len(price_filtered_symbols))
        #symbol_list = codes[0:100]
        symbol_list = price_filtered_symbols
        print("Symbols being screened:")
        print(symbol_list)
        print("Total symbols:", len(symbol_list))

        # Step 1: Run the screener
        print(openai_api_key)
        df_candidates = get_penny_stocks(symbol_list, openai_api_key)

        # Step 2: AI scoring/recommendation
        results = []
        for i, row in df_candidates.iterrows():
            rec = compute_final_score(row, openai_api_key, news=row.get('News Sentiment Text'))
            results.append({**row.to_dict(), **rec})
        df_results = pd.DataFrame(results)

        # Display table with filtering
        if not df_results.empty:
            st.success(f"Found {len(df_results)} screened penny stocks.")
            # Show top results with AI recommendation and justifications
            st.dataframe(
                df_results[['Symbol','Name','Price','Final Score','Recommendation','Justification']],
                use_container_width=True
            )
            st.download_button(
                "Download Results as CSV",
                data=df_results.to_csv(index=False), 
                file_name="penny_stock_screened.csv"
            )
        else:
            st.info("No qualified penny stocks found with current filters. Try again later or adjust limits in Penny_config.py.")
