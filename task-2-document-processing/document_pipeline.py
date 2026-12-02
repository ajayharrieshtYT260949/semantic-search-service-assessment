import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pymupdf as fitz
import numpy as np
import pandas as pd
from docx import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


BASE = Path(__file__).parent
DATA = BASE / "data"
RESULTS = BASE / "results"
INDEX_FILE = RESULTS / "chunks.jsonl"

DATA.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

# ---------------------------------------------------------
# 1. CREATE FIVE SAMPLE DOCUMENTS
# ---------------------------------------------------------

documents = {
    "engineering_handbook.pdf": [
        ("Software Development", """
Software development teams use Java and Python to build reliable applications.
The engineering team follows code reviews, automated testing, and continuous
integration. Every feature must include unit tests and technical documentation.
Developers should use version control and create a separate branch for each task.
"""),
        ("System Reliability", """
Production services must provide reliable responses and recover from failures.
Monitoring tools track CPU usage, memory consumption, response time, and errors.
The engineering team reviews system logs and resolves critical incidents.
Backups must be tested regularly to ensure successful data recovery.
"""),
        ("Deployment", """
Applications are deployed through a controlled release process.
The deployment pipeline runs automated tests before releasing new versions.
Developers must document configuration changes and maintain rollback procedures.
"""),
    ],
    "finance_policy.pdf": [
        ("Expense Management", """
Employees must submit business expenses with valid receipts.
The finance department reviews expense claims and verifies supporting documents.
Travel, accommodation, and approved equipment expenses may be reimbursed.
Personal purchases are not eligible for reimbursement.
"""),
        ("Invoices", """
Customer invoices must be paid within thirty days of the invoice date.
The accounts team tracks outstanding invoices and sends payment reminders.
Monthly financial reports summarize revenue, expenses, and outstanding balances.
"""),
        ("Budgeting", """
Department managers prepare annual budgets with the finance department.
Budget changes require management approval and supporting justification.
Financial records must be retained for audit and compliance purposes.
"""),
    ],
    "hr_policy.docx": [
        ("Employee Benefits", """
The company provides health insurance to all eligible employees.
Medical coverage includes hospital treatment and emergency expenses.
Employees can contact Human Resources for insurance enrollment assistance.
"""),
        ("Leave Policy", """
Employees receive annual paid leave according to company policy.
Leave requests must be submitted through the HR portal.
Managers review leave requests based on team availability.
Sick leave may require supporting medical documentation.
"""),
        ("Recruitment", """
The recruitment team reviews applications and schedules technical interviews.
Candidates are evaluated on relevant skills, communication, and problem solving.
New employees complete an onboarding program during their first week.
"""),
    ],
    "security_guidelines.txt": [
        ("Password Security", """
Employees must use strong passwords and never share account credentials.
Multi-factor authentication must be enabled for company systems.
Passwords should be changed immediately if an account may be compromised.
"""),
        ("Data Protection", """
Confidential company information must only be shared with authorized users.
Sensitive files must be encrypted during storage and transmission.
Employees must report suspected security incidents to the security team.
"""),
        ("Network Security", """
Company devices must use approved security software and firewall settings.
Unknown email attachments and suspicious links must not be opened.
Security updates should be installed as soon as they are approved.
"""),
    ],
    "operations_manual.pdf": [
        ("Customer Support", """
Customer support teams respond to customer questions and technical issues.
Support tickets must include a description, priority, and resolution status.
Critical incidents should be escalated to the operations manager.
"""),
        ("Service Availability", """
The operations team monitors service availability throughout the day.
Scheduled maintenance must be announced before the maintenance window.
Incident reports should document the cause, impact, and corrective action.
"""),
        ("Data Backup", """
Important business data must be backed up on a regular schedule.
Backup restoration tests verify that stored information can be recovered.
Backup failures must be reported and investigated immediately.
"""),
    ],
}


def create_pdf(path, sections):
    pdf = fitz.open()
    for heading, content in sections:
        page = pdf.new_page()
        page.insert_text((60, 60), heading, fontsize=18)
        page.insert_textbox(
            fitz.Rect(60, 100, 530, 750),
            content.strip(),
            fontsize=11,
            lineheight=1.5,
        )
    pdf.save(path)
    pdf.close()


def create_documents():
    for filename, sections in documents.items():
        path = DATA / filename

        if filename.endswith(".pdf"):
            create_pdf(path, sections)

        elif filename.endswith(".docx"):
            doc = Document()
            for heading, content in sections:
                doc.add_heading(heading, level=1)
                doc.add_paragraph(content.strip())
            doc.save(path)

        else:
            with open(path, "w", encoding="utf-8") as file:
                for heading, content in sections:
                    file.write(f"{heading}\n{content.strip()}\n\n")

    print(f"Created {len(documents)} sample documents in {DATA}")


# ---------------------------------------------------------
# 2. EXTRACT DOCUMENT TEXT
# ---------------------------------------------------------

def extract_documents():
    extracted = []

    for path in sorted(DATA.iterdir()):
        if path.suffix.lower() == ".pdf":
            pdf = fitz.open(path)
            for page_number, page in enumerate(pdf, start=1):
                text = page.get_text().strip()
                if text:
                    extracted.append({
                        "source": path.name,
                        "page": page_number,
                        "section": text.splitlines()[0][:100],
                        "text": text,
                        "doc_type": "PDF",
                    })
            pdf.close()

        elif path.suffix.lower() == ".docx":
            doc = Document(path)
            current_section = "General"
            for paragraph in doc.paragraphs:
                text = paragraph.text.strip()
                if not text:
                    continue
                if paragraph.style.name.startswith("Heading"):
                    current_section = text
                else:
                    extracted.append({
                        "source": path.name,
                        "page": 1,
                        "section": current_section,
                        "text": text,
                        "doc_type": "DOCX",
                    })

        elif path.suffix.lower() == ".txt":
            content = path.read_text(encoding="utf-8")
            current_section = "General"
            for line in content.splitlines():
                line = line.strip()
                if not line:
                    continue
                if len(line.split()) <= 5 and not line.endswith("."):
                    current_section = line
                else:
                    extracted.append({
                        "source": path.name,
                        "page": 1,
                        "section": current_section,
                        "text": line,
                        "doc_type": "TXT",
                    })

    print(f"Extracted {len(extracted)} text sections")
    return extracted


# ---------------------------------------------------------
# 3. CHUNKING STRATEGIES
# ---------------------------------------------------------

def fixed_word_chunks(text, chunk_size=128, overlap=20):
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        if chunk.strip():
            chunks.append(chunk)
        if end >= len(words):
            break
        start = end - overlap

    return chunks


def sentence_chunks(text, max_words=100):
    import re

    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks = []
    current = []

    for sentence in sentences:
        if len((" ".join(current + [sentence])).split()) > max_words and current:
            chunks.append(" ".join(current))
            current = []
        current.append(sentence)

    if current:
        chunks.append(" ".join(current))

    return chunks


def recursive_chunks(text, chunk_size=512, overlap=50):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_text(text)


def compare_chunking(extracted):
    # Combine extracted sections into a larger benchmark corpus.
    corpus = "\n\n".join(item["text"] for item in extracted)
    benchmark_text = "\n\n".join([corpus] * 5)

    rows = []

    for size in [128, 256, 512, 1024]:
        rows.append({
            "chunk_size_words": size,
            "fixed_word_chunks": len(
                fixed_word_chunks(benchmark_text, size, 20)
            ),
            "sentence_chunks": len(sentence_chunks(benchmark_text, size)),
            "recursive_chunks": len(
                recursive_chunks(benchmark_text, size * 5, 50)
            ),
        })

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "chunking_comparison.csv", index=False)

    print("\n--- CHUNKING STRATEGY COMPARISON ---")
    print("Benchmark: combined extracted corpus repeated five times")
    print(df.to_string(index=False))

    print("\n--- SENTENCE CHUNKING EXAMPLE ---")
    for chunk in sentence_chunks(extracted[0]["text"], max_words=25)[:2]:
        print(chunk, "\n")


# ---------------------------------------------------------
# 4. CHUNK METADATA AND STABLE IDENTIFIERS
# ---------------------------------------------------------

def stable_id(source, page, section, chunk_text):
    raw = f"{source}|{page}|{section}|{chunk_text}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def build_chunks(extracted, chunk_size=128, overlap=20):
    chunks = []

    for item in extracted:
        text_chunks = fixed_word_chunks(
            item["text"], chunk_size, overlap
        )

        for index, chunk_text in enumerate(text_chunks):
            chunks.append({
                "id": stable_id(
                    item["source"],
                    item["page"],
                    item["section"],
                    chunk_text,
                ),
                "source": item["source"],
                "page": item["page"],
                "section": item["section"],
                "created_at": datetime.now(timezone.utc).isoformat(),
                "chunk_index": index,
                "doc_type": item["doc_type"],
                "text": chunk_text,
            })

    return chunks


def save_index(chunks):
    # A dictionary keyed by stable ID prevents duplicate records.
    existing = {}

    if INDEX_FILE.exists():
        for line in INDEX_FILE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                existing[record["id"]] = record

    for chunk in chunks:
        existing[chunk["id"]] = chunk

    INDEX_FILE.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False)
                  for item in existing.values()),
        encoding="utf-8",
    )

    return len(existing)


def load_index():
    if not INDEX_FILE.exists():
        return []

    return [
        json.loads(line)
        for line in INDEX_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_idempotency(chunks):
    print("\n--- IDEMPOTENT INDEXING TEST ---")
    first_count = save_index(chunks)
    second_count = save_index(chunks)

    print("Count after first indexing:", first_count)
    print("Count after second indexing:", second_count)
    print("No duplicate growth:", first_count == second_count)


def test_incremental_update(extracted):
    print("\n--- INCREMENTAL REINDEX TEST ---")

    original = extracted[0]
    updated = dict(original)
    updated["text"] += (
        " New policy: engineering documentation must be reviewed quarterly."
    )

    before = build_chunks([original])
    after = build_chunks([updated])

    before_ids = {item["id"] for item in before}
    after_ids = {item["id"] for item in after}

    print("Original chunk count:", len(before_ids))
    print("Updated chunk count:", len(after_ids))
    print("Changed/new chunk IDs:", len(after_ids - before_ids))
    print("Removed chunk IDs:", len(before_ids - after_ids))
    print("Only changed chunk content receives new IDs.")


# ---------------------------------------------------------
# 5. RETRIEVAL EXPERIMENT: 10 QUERIES, FOUR CHUNK SIZES
# ---------------------------------------------------------

QUERIES = [
    ("How does the engineering team review code?", "engineering_handbook.pdf", 1),
    ("How are production failures monitored?", "engineering_handbook.pdf", 2),
    ("What is the invoice payment deadline?", "finance_policy.pdf", 2),
    ("Who approves department budgets?", "finance_policy.pdf", 3),
    ("What medical insurance benefits are provided?", "hr_policy.docx", 1),
    ("How do employees request annual leave?", "hr_policy.docx", 1),
    ("How should employees protect passwords?", "security_guidelines.txt", 1),
    ("How is confidential data protected?", "security_guidelines.txt", 1),
    ("How are customer support tickets handled?", "operations_manual.pdf", 1),
    ("How often is business data backed up?", "operations_manual.pdf", 3),
]


def evaluate_retrieval(extracted):
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    results = []

    for size in [128, 256, 512, 1024]:
        chunks = build_chunks(extracted, chunk_size=size, overlap=20)
        texts = [item["text"] for item in chunks]

        embeddings = model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        )

        hits = {1: 0, 3: 0, 5: 0}
        reciprocal_ranks = []

        for query, expected_source, expected_page in QUERIES:
            query_embedding = model.encode(
                [query], normalize_embeddings=True
            )
            scores = cosine_similarity(query_embedding, embeddings)[0]
            ranked = np.argsort(scores)[::-1]

            relevant_rank = None
            for rank, index in enumerate(ranked, start=1):
                item = chunks[index]
                if (item["source"] == expected_source
                        and item["page"] == expected_page):
                    relevant_rank = rank
                    break

            if relevant_rank is not None:
                reciprocal_ranks.append(1 / relevant_rank)
                for k in hits:
                    if relevant_rank <= k:
                        hits[k] += 1
            else:
                reciprocal_ranks.append(0)

        total = len(QUERIES)
        results.append({
            "chunk_size_words": size,
            "chunk_count": len(chunks),
            "hit_at_1": round(hits[1] / total, 3),
            "hit_at_3": round(hits[3] / total, 3),
            "hit_at_5": round(hits[5] / total, 3),
            "MRR": round(float(np.mean(reciprocal_ranks)), 3),
        })

    df = pd.DataFrame(results)
    df.to_csv(RESULTS / "retrieval_evaluation.csv", index=False)

    print("\n--- RETRIEVAL EVALUATION ---")
    print(df.to_string(index=False))


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

if __name__ == "__main__":
    start = time.perf_counter()

    print("TASK 2: DOCUMENT PROCESSING AND CHUNKING")
    create_documents()

    extracted = extract_documents()
    compare_chunking(extracted)

    chunks = build_chunks(extracted)
    print("\nTotal chunks created:", len(chunks))

    if chunks:
        print("\n--- SAMPLE CHUNK METADATA ---")
        print(json.dumps(chunks[0], indent=2))

    test_idempotency(chunks)
    test_incremental_update(extracted)
    evaluate_retrieval(extracted)

    elapsed = time.perf_counter() - start
    print(f"\nTASK 2 COMPLETED in {elapsed:.2f} seconds")