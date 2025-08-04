import os
import sys
import time
import gc
import logging
import traceback
from document_parser import extract_text_from_pdf
from embed_store import embed_and_store, get_company_from_filename
from langchain.docstore.document import Document

# Configure logging with Windows compatibility
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filename='data/batch_processing.log',
    encoding='utf-8'  # Add UTF-8 encoding for log file
)
logger = logging.getLogger()

# Windows console encoding fix
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8')  # Python 3.7+
    sys.stderr.reconfigure(encoding='utf-8')

def process_directory(directory):
    if not os.path.exists(directory):
        logger.error(f"Directory not found: {directory}")
        print(f"ERROR: Directory {directory} does not exist")
        return 1
    
    pdf_files = [f for f in os.listdir(directory) if f.endswith(".pdf")]
    if not pdf_files:
        logger.info("No PDF files found in directory")
        print("INFO: No PDF files found in directory")
        return 0
    
    total_files = len(pdf_files)
    logger.info(f"Found {total_files} PDF files. Starting processing...")
    print(f"SEARCH: Found {total_files} PDF files. Starting processing...")
    
    # Process in batches to manage memory
    batch_size = 5
    processed_count = 0
    start_time = time.time()
    
    for batch_start in range(0, total_files, batch_size):
        batch_files = pdf_files[batch_start:batch_start + batch_size]
        
        for filename in batch_files:
            processed_count += 1
            file_path = os.path.join(directory, filename)
            logger.info(f"[{processed_count}/{total_files}] Processing {filename}")
            print(f"PROCESSING: [{processed_count}/{total_files}] Processing {filename}...")
            
            try:
                file_start = time.time()
                raw_text = extract_text_from_pdf(file_path)
                
                # Chunk text and create documents
                text_chunks = raw_text.split("\n\n")
                company = get_company_from_filename(filename)
                documents = [
                    Document(page_content=chunk, metadata={"company": company})
                    for chunk in text_chunks if chunk.strip()
                ]
                
                # Embed and store
                embed_and_store(text_chunks, documents)
                
                file_duration = time.time() - file_start
                logger.info(f"SUCCESS: Processed {filename} in {file_duration:.2f}s")
                print(f"SUCCESS: Processed {filename} in {file_duration:.2f}s")
                
            except Exception as e:
                logger.error(f"ERROR: Failed {filename}: {str(e)}\n{traceback.format_exc()}")
                print(f"ERROR: Failed to process {filename}: {str(e)}")
            
            # Force garbage collection after each file
            gc.collect()
        
        # Progress update after each batch
        batch_progress = processed_count / total_files * 100
        elapsed = time.time() - start_time
        logger.info(f"PROGRESS: {batch_progress:.1f}% ({processed_count}/{total_files})")
        print(f"PROGRESS: {batch_progress:.1f}% | Elapsed: {elapsed//60:.0f}m {elapsed%60:.0f}s")
    
    total_duration = time.time() - start_time
    logger.info(f"COMPLETE: Batch processing completed in {total_duration:.2f} seconds")
    print(f"COMPLETE: Successfully processed {processed_count}/{total_files} files in {total_duration//60:.0f}m {total_duration%60:.0f}s")
    return 0

if __name__ == "__main__":
    directory = sys.argv[1] if len(sys.argv) > 1 else "data/batch_docs"
    sys.exit(process_directory(directory))
