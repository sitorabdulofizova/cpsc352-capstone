import os
import sys
import json

def verify_corpus(corpus_path="corpus.json"):
    """
    Audits an ingested corpus file against the CPSC 352 Capstone Non-Negotiables:
    1. Scale Floor: >= 100 documents
    2. Word Floor:  >= 25,000 total words
    3. Schema Check: each item must contain 'doc_id', 'title', and 'text'
    4. Quality Check: no empty documents; reasonable average length
    """
    if not os.path.exists(corpus_path):
        print(f"❌ Error: File not found at '{corpus_path}'")
        return False

    with open(corpus_path, "r", encoding="utf-8") as f:
        try:
            corpus = json.load(f)
        except Exception as e:
            print(f"❌ Error: Failed to parse JSON in '{corpus_path}': {e}")
            return False

    if not isinstance(corpus, list):
        print(f"❌ Error: Corpus JSON must be a list of document dictionaries.")
        return False

    num_docs = len(corpus)
    doc_lengths = []
    missing_fields = 0
    empty_docs = 0

    for i, doc in enumerate(corpus):
        if not isinstance(doc, dict):
            print(f"❌ Error: Item at index {i} is not a dictionary.")
            return False
        for req_field in ["doc_id", "title", "text"]:
            if req_field not in doc or not str(doc[req_field]).strip():
                missing_fields += 1
        
        words = len(str(doc.get("text", "")).split())
        doc_lengths.append(words)
        if words == 0:
            empty_docs += 1

    total_words = sum(doc_lengths)
    avg_words = total_words / max(num_docs, 1)

    print("=" * 65)
    print("      CPSC 352 CAPSTONE CORPUS SCALE & HEALTH AUDIT")
    print("=" * 65)
    print(f"Target File:           {corpus_path}")
    print(f"Total Documents:       {num_docs} {'✅ (Meets >= 100 floor)' if num_docs >= 100 else '❌ (BELOW 100 FLOOR!)'}")
    print(f"Total Word Count:      {total_words:,} words {'✅ (Meets >= 25k floor)' if total_words >= 25000 else '❌ (BELOW 25K FLOOR!)'}")
    print(f"Average Document Size: {avg_words:.1f} words/doc")
    print(f"Min / Max Document:    {min(doc_lengths) if doc_lengths else 0} / {max(doc_lengths) if doc_lengths else 0} words")
    print(f"Empty Documents:       {empty_docs} {'✅' if empty_docs == 0 else '❌'}")
    print(f"Missing Schema Fields: {missing_fields} {'✅' if missing_fields == 0 else '❌'}")
    print("=" * 65)

    passed = (num_docs >= 100) and (total_words >= 25000) and (missing_fields == 0) and (empty_docs == 0)
    if passed:
        print("🎉 STATUS: PASSED! Your corpus satisfies all Capstone requirements.")
    else:
        print("⚠️ STATUS: FAILED. Please review the errors above before submitting.")
    print("=" * 65)
    return passed

if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "corpus.json"
    verify_corpus(target)
