import pdfplumber
import camelot
import re

def extract_text_from_pdf(pdf_path):
    text = ""
    tables_text = ""
    
    # Extract text content
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text += page.extract_text() or ""
    
    # Extract tables using Camelot (optimized for financial reports)
    try:
        tables = camelot.read_pdf(
            pdf_path, 
            pages='all',
            flavor='stream',  # 5-10x faster than lattice
            suppress_stdout=True,
            table_areas=['50,80,90,30'],  # Focus on financial statement areas
            columns=['100,200,300']        # Common financial column positions
        )
        for i, table in enumerate(tables):
            tables_text += f"\n\n**Table {i+1}:**\n"
            tables_text += table.df.to_markdown(index=False)
    except Exception as e:
        print(f"Table extraction error: {str(e)}")
    
    return text + tables_text
