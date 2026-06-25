import os
import uuid
import tempfile
import numpy as np
from flask import Flask, request, render_template_string, session, redirect, url_for

from engine import (
    extract_text,
    chunk_pages,
    embed_chunks,
    retrieve_from_chunks,
    generate_answer
)

app = Flask(__name__)

app.secret_key = os.environ.get("SECRET_KEY", os.urandom(24))
app.config['SESSION_COOKIE_SECURE'] = True          
app.config['SESSION_COOKIE_HTTPONLY'] = True        
app.config['SESSION_COOKIE_SAMESITE'] = 'None'      


user_data = {}


HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Document Q&A</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <style>
        body { background-color: #f8f9fa; }
        .container { max-width: 850px; margin-top: 3rem; }
        .card { border-radius: 12px; box-shadow: 0 2px 12px rgba(0,0,0,0.08); }
        .source-item {
            background: #fff; border-left: 4px solid #0d6efd;
            padding: 0.75rem 1rem; margin-bottom: 0.75rem; border-radius: 6px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        }
        .relevance-bar { height: 6px; border-radius: 3px; background-color: #e9ecef; margin: 6px 0 10px; }
        .relevance-fill { height: 100%; border-radius: 3px; background-color: #198754; width: 0%; }
        .spinner-overlay {
            display: none; position: fixed; top: 0; left: 0;
            width: 100%; height: 100%; background: rgba(255,255,255,0.8);
            z-index: 9999; text-align: center; padding-top: 20%;
        }
    </style>
</head>
<body>

<div class="spinner-overlay" id="loadingSpinner">
    <div class="spinner-border text-primary" role="status" style="width: 3rem; height: 3rem;">
        <span class="visually-hidden">Loading...</span>
    </div>
    <p class="mt-3 fw-semibold text-secondary" id="spinnerMessage">Processing...</p>
</div>

<div class="container">
    <div class="text-center mb-5">
        <h1 class="fw-bold">📄 Document Q&A</h1>
        <p class="text-muted">Upload a PDF and ask questions about its content</p>
    </div>

    <!-- Upload form -->
    <div class="card p-4 mb-4">
        <h5 class="mb-3">1. Upload your PDF</h5>
        <form method="POST" action="/upload" enctype="multipart/form-data" onsubmit="uploadStart()">
            <div class="input-group">
                <input type="file" name="pdf_file" class="form-control" accept=".pdf" required>
                <button type="submit" class="btn btn-success">Process PDF</button>
            </div>
        </form>
        {% if upload_status %}
            <div class="mt-3 alert alert-success">{{ upload_status }}</div>
        {% endif %}
        {% if error %}
            <div class="mt-3 alert alert-danger">{{ error }}</div>
        {% endif %}
    </div>

    <!-- Show current document info (only when a document is loaded) -->
    {% if document_ready %}
    <div class="card p-4 mb-4">
        <h5 class="mb-3">📁 Current document</h5>
        <p><strong>{{ current_filename }}</strong> – {{ current_chunk_count }} chunks ready.</p>
        <p class="text-muted">Upload a new PDF to replace this document.</p>
    </div>
    {% endif %}

    <!-- Q&A form (only when a document is loaded) -->
    {% if document_ready %}
    <div class="card p-4 mb-4">
        <h5 class="mb-3">2. Ask a question</h5>
        <form method="POST" action="/ask" onsubmit="askStart()">
            <div class="input-group input-group-lg">
                <input type="text" name="question" class="form-control" placeholder="e.g. What are the key findings?" required autofocus>
                <button type="submit" class="btn btn-primary px-4">
                    <span id="submitText">Ask</span>
                    <span id="submitSpinner" class="spinner-border spinner-border-sm d-none" role="status"></span>
                </button>
            </div>
        </form>
    </div>
    {% endif %}

    {% if question %}
    <!-- Results -->
    <div class="card p-4 mb-4">
        <h5 class="text-secondary mb-3">❓ Question</h5>
        <p class="fs-5 fw-semibold">{{ question }}</p>
    </div>
    <div class="card p-4 mb-4">
        <h5 class="text-secondary mb-3">💡 Answer</h5>
        <div class="fs-6">{{ answer | replace('\n', '<br>') | safe }}</div>
    </div>
    <div class="card p-4">
        <h5 class="text-secondary mb-3">📚 Sources (top {{ sources|length }})</h5>
        {% for source in sources %}
        <div class="source-item">
            <div class="d-flex justify-content-between align-items-start">
                <strong>Page {{ source.page_number }}</strong>
                <span class="badge bg-success">{{ "%.0f"|format(source.similarity * 100) }}% match</span>
            </div>
            <div class="relevance-bar">
                <div class="relevance-fill" style="width: {{ source.similarity * 100 }}%;"></div>
            </div>
            <small class="text-muted">{{ source.text[:300] }}{% if source.text|length > 300 %}...{% endif %}</small>
        </div>
        {% endfor %}
    </div>
    {% endif %}
</div>

<script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
<script>
    function uploadStart() {
        document.getElementById('loadingSpinner').style.display = 'block';
        document.getElementById('spinnerMessage').innerText = 'Extracting text and building embeddings...';
    }
    function askStart() {
        document.getElementById('loadingSpinner').style.display = 'block';
        document.getElementById('spinnerMessage').innerText = 'Searching the document...';
        document.getElementById('submitText').classList.add('d-none');
        document.getElementById('submitSpinner').classList.remove('d-none');
    }
    window.addEventListener('pageshow', function() {
        document.getElementById('loadingSpinner').style.display = 'none';
        document.getElementById('submitText')?.classList.remove('d-none');
        document.getElementById('submitSpinner')?.classList.add('d-none');
    });
</script>
</body>
</html>
"""


@app.route("/", methods=["GET"])
def home():
    user_id = session.get("user_id")
    doc_ready = user_id in user_data
    current_filename = ""
    current_chunk_count = 0

    print(f"DEBUG home: session = {dict(session)}")
    print(f"DEBUG home: user_data keys = {list(user_data.keys())}")

    if doc_ready:
        data = user_data[user_id]
        current_filename = data["filename"]
        current_chunk_count = len(data["chunks"])

    return render_template_string(
        HTML_TEMPLATE,
        document_ready=doc_ready,
        current_filename=current_filename,
        current_chunk_count=current_chunk_count,
        upload_status=request.args.get("upload_status", ""),
        error=request.args.get("error", "")
    )

@app.route("/upload", methods=["POST"])
def upload():
    if "pdf_file" not in request.files:
        return redirect(url_for("home", error="No file selected"))
    file = request.files["pdf_file"]
    if file.filename == "":
        return redirect(url_for("home", error="No file selected"))
    if not file.filename.lower().endswith(".pdf"):
        return redirect(url_for("home", error="Only PDF files are allowed"))

    if "user_id" not in session:
        session["user_id"] = str(uuid.uuid4())
    user_id = session["user_id"]

  
    print(f"DEBUG upload: user_id = {user_id}")
    print(f"DEBUG upload: session = {dict(session)}")

    temp_dir = tempfile.mkdtemp()
    pdf_path = os.path.join(temp_dir, "upload.pdf")
    file.save(pdf_path)

    try:
        pages_text = extract_text(pdf_path)
        new_chunks = chunk_pages(pages_text)
        if not new_chunks:
            return redirect(url_for("home", error="No extractable text found in the PDF."))
        new_chunks, new_embeddings = embed_chunks(new_chunks)

        user_data[user_id] = {
            "filename": file.filename,
            "chunks": new_chunks,
            "embeddings": new_embeddings
        }

      
        print(f"DEBUG upload: user_data keys = {list(user_data.keys())}")

        total_chunks = len(new_chunks)
    except Exception as e:
        return redirect(url_for("home", error=f"Processing failed: {str(e)}"))
    finally:
        os.remove(pdf_path)
        os.rmdir(temp_dir)

    return redirect(url_for("home",
        upload_status=f"✅ Uploaded '{file.filename}' successfully. {total_chunks} chunks ready for Q&A."))

@app.route("/ask", methods=["POST"])
def ask():
    user_id = session.get("user_id")
    if not user_id or user_id not in user_data:
        return redirect(url_for("home", error="Please upload a PDF first."))
    question = request.form["question"]
    data = user_data[user_id]
    top_chunks = retrieve_from_chunks(question, data["chunks"], data["embeddings"])
    answer = generate_answer(question, top_chunks)

    source_objs = [ 
        {"page_number": c["page_number"], "similarity": c["similarity"], "text": c["text"]}
        for c in top_chunks
    ]
    return render_template_string(
        HTML_TEMPLATE,
        question=question,
        answer=answer,
        sources=source_objs,
        document_ready=True,
        current_filename=data["filename"],
        current_chunk_count=len(data["chunks"]),
        upload_status="",
        error=""
    )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860)