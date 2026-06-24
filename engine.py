import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter
import google.generativeai as genai
from sentence_transformers import SentenceTransformer
import numpy as np
from dotenv import load_dotenv

load_dotenv()
genai.configure(api_key=os.environ["GEMINI_API_KEY"])

embed_model = SentenceTransformer('all-MiniLM-L6-v2')
print("✅ Embedding model loaded.")
def extract_text(filepath):
    pages_text = []
    with pdfplumber.open(filepath) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            pages_text.append(text if text else "")
    return pages_text
def chunk_pages(pages_text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=400,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    all_chunks = []
    chunk_ids = 0

    for page_num, page_test in enumerate(pages_text, start=1):
        if not page_test.strip():
            continue

        chunks = splitter.split_text(page_test)
        for chunk in chunks:
            if len(chunk.strip()) < 50:
                continue
            all_chunks.append({
                "chunk_id": chunk_ids,
                "page_number": page_num,
                "text": chunk.strip()
            })
            chunk_ids += 1

    return all_chunks
def embed_chunks(chunks):
    texts = [c["text"] for c in chunks]
    embeddings = embed_model.encode(texts, show_progress_bar=False)
    for i, chunk in enumerate(chunks):
        chunk["embeddings"] = embeddings[i].tolist()
    return chunks, np.array(embeddings)
def retrieve_from_chunks(query, chunks, embed_arr, top_k=3):
    if not chunks:
        return []

    query_embed = embed_model.encode([query])
    similarities = np.dot(embed_arr, query_embed.T).flatten()
    top_indices = np.argsort(similarities)[::-1][:top_k]
    results = []

    for idx in top_indices:
        c = chunks[idx]
        results.append({
            "chunk_id": c["chunk_id"],
            "page_number": c["page_number"],
            "similarity": float(similarities[idx]),
            "text": c["text"]
        })
    return results
def generate_answer(query, top_chunks):
    if not top_chunks:
        return "No relevant content found."
    context_part = [f"[Page {c['page_number']}]: {c['text']}" for c in top_chunks]
    context = "\n\n".join(context_part)

    system_prompt = (
        "You are a helpful research assistant. "
        "Answer the user's question using ONLY the provided context. "
        "If the answer cannot be found in the context, say 'I cannot find the answer in the document.' "
        "Always cite the page numbers when you use information from them."
    )

    prompt = f"{system_prompt}\n\nContext:\n{context}\n\nQuestion: {query}\nAnswer:"

    model = genai.GenerativeModel("gemini-2.5-flash")
    response = model.generate_content(prompt)
    return response.text