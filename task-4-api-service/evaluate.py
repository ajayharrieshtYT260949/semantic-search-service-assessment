
import csv
import json
import requests
from pathlib import Path

API_URL = "http://127.0.0.1:8000/search"
API_KEY = "assessment-local-key"

# Each expected source and page is based on the actual Task 2 corpus.
QUERIES = [
    ("Java and Python software development practices", "engineering_handbook.pdf", 1),
    ("Monitoring CPU memory and application reliability", "engineering_handbook.pdf", 2),
    ("Deployment pipeline testing and rollback procedures", "engineering_handbook.pdf", 3),

    ("Employee expense claims and reimbursement", "finance_policy.pdf", 1),
    ("Invoice processing and payment requirements", "finance_policy.pdf", 2),
    ("Annual department budgets and approvals", "finance_policy.pdf", 3),

    ("Employee health insurance and benefits", "hr_policy.docx", 1),
    ("Annual paid leave and employee leave policy", "hr_policy.docx", 1),
    ("Hiring and recruitment procedures", "hr_policy.docx", 1),

    ("Customer complaints and support response", "operations_manual.pdf", 1),
    ("Service availability and uptime", "operations_manual.pdf", 2),
    ("Backup schedules and data restoration", "operations_manual.pdf", 3),

    ("Password complexity and account security", "security_guidelines.txt", 1),
    ("Protecting confidential information and personal data", "security_guidelines.txt", 1),
    ("Network security and access control", "security_guidelines.txt", 1),
]


def evaluate(min_score=None):
    rows = []

    for query, expected_source, expected_page in QUERIES:
        payload = {"query": query, "top_k": 5}
        if min_score is not None:
            payload["min_score"] = min_score

        response = requests.post(
            API_URL,
            headers={"X-API-Key": API_KEY},
            json=payload,
            timeout=60
        )
        response.raise_for_status()

        results = response.json()["results"]

        rank = None
        for position, result in enumerate(results, start=1):
            if (
                result["source"] == expected_source
                and result["page"] == expected_page
            ):
                rank = position
                break

        rows.append({
            "query": query,
            "expected_source": expected_source,
            "expected_page": expected_page,
            "relevant_rank": rank,
            "hit_at_1": int(rank == 1),
            "hit_at_3": int(rank is not None and rank <= 3),
            "hit_at_5": int(rank is not None and rank <= 5),
            "reciprocal_rank": 1 / rank if rank else 0
        })

    total = len(rows)
    metrics = {
        "queries": total,
        "hit_at_1": round(sum(r["hit_at_1"] for r in rows) / total, 4),
        "hit_at_3": round(sum(r["hit_at_3"] for r in rows) / total, 4),
        "hit_at_5": round(sum(r["hit_at_5"] for r in rows) / total, 4),
        "mrr": round(sum(r["reciprocal_rank"] for r in rows) / total, 4)
    }

    return rows, metrics


def main():
    output_dir = Path(__file__).parent / "results"
    output_dir.mkdir(exist_ok=True)

    configurations = {
        "baseline": None,
        "minimum_score_0.15": 0.15
    }

    all_rows = []
    summary = {}

    for name, threshold in configurations.items():
        print(f"\n--- CONFIGURATION: {name} ---")

        rows, metrics = evaluate(threshold)
        summary[name] = metrics

        for row in rows:
            row["configuration"] = name
            all_rows.append(row)

        print(json.dumps(metrics, indent=2))

    csv_path = output_dir / "retrieval_evaluation.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=all_rows[0].keys())
        writer.writeheader()
        writer.writerows(all_rows)

    json_path = output_dir / "retrieval_evaluation_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n--- CONFIGURATION COMPARISON ---")
    for name, metrics in summary.items():
        print(
            f"{name}: "
            f"Hit@1={metrics['hit_at_1']}, "
            f"Hit@3={metrics['hit_at_3']}, "
            f"Hit@5={metrics['hit_at_5']}, "
            f"MRR={metrics['mrr']}"
        )

    print("\nSaved evaluation CSV:", csv_path)
    print("Saved summary JSON:", json_path)


if __name__ == "__main__":
    main()
