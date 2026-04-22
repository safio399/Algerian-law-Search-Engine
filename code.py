#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import re
import math
from collections import defaultdict
from typing import List

# ======================================================
# Arabic Preprocessing
# ======================================================

ARABIC_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670]")
ARABIC_PUNCTUATION = re.compile(r"[\u060c\u061b\u061f\u0640\u00ab\u00bb\u201c\u201d()]")

def normalize_arabic(text: str) -> str:
    text = ARABIC_DIACRITICS.sub("", text)
    text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    text = text.replace("ى", "ي")
    text = text.replace("ؤ", "و").replace("ئ", "ي")
    text = text.replace("ة", "ه")
    return text

def tokenize(text: str) -> List[str]:
    return re.findall(r"[\u0600-\u06FF0-9]+", text)

def preprocess(text: str) -> List[str]:
    text = normalize_arabic(text)
    text = ARABIC_PUNCTUATION.sub(" ", text)
    tokens = tokenize(text)
    return [t for t in tokens if len(t) > 1]

# ======================================================
# Load Documents
# ======================================================

def load_documents(folder: str):
    docs, tokenized = {}, {}
    files = sorted(f for f in os.listdir(folder) if f.endswith(".txt"))
    for i, fname in enumerate(files, 1):
        doc_id = f"doc{i}"
        with open(os.path.join(folder, fname), encoding="utf-8") as f:
            text = f.read()
        docs[doc_id] = text
        tokenized[doc_id] = preprocess(text)
    return docs, tokenized

# ======================================================
# Positional Inverted Index
# ======================================================

def build_positional_index(tokenized_docs):
    index = defaultdict(lambda: {"df": 0, "postings": defaultdict(list)})
    for doc_id, tokens in tokenized_docs.items():
        seen = set()
        for pos, term in enumerate(tokens):
            index[term]["postings"][doc_id].append(pos)
            if term not in seen:
                index[term]["df"] += 1
                seen.add(term)
    return index

def save_index(index, filename="index.txt"):
    with open(filename, "w", encoding="utf-8") as f:
        for term in sorted(index):
            f.write(f"{term}:{index[term]['df']}\n{{\n")
            for doc in sorted(index[term]["postings"]):
                pos = ", ".join(map(str, index[term]["postings"][doc]))
                f.write(f"  {doc}: {pos}\n")
            f.write("}\n\n")

# ======================================================
# Boolean / Phrase / Proximity
# ======================================================

def get_docs(index, term):
    return set(index[term]["postings"].keys()) if term in index else set()

def phrase_search(index, terms):
    docs = get_docs(index, terms[0])
    for t in terms[1:]:
        docs &= get_docs(index, t)
    res = set()
    for d in docs:
        positions = [index[t]["postings"][d] for t in terms]
        for p in positions[0]:
            if all(p+i in positions[i] for i in range(len(terms))):
                res.add(d)
                break
    return res

def proximity_search(index, t1, t2, k):
    docs = get_docs(index, t1) & get_docs(index, t2)
    res = set()
    for d in docs:
        for p1 in index[t1]["postings"][d]:
            for p2 in index[t2]["postings"][d]:
                if abs(p1 - p2) <= k:
                    res.add(d)
                    break
    return res

def execute_boolean_query(index, query, all_docs):
    query = normalize_arabic(query.strip())

    prox = re.match(r"#(\d+)\(([^,]+),([^)]+)\)", query)
    if prox:
        return proximity_search(index, prox[2], prox[3], int(prox[1]))

    if query.startswith('"') and query.endswith('"'):
        return phrase_search(index, preprocess(query[1:-1]))

    if " AND NOT " in query:
        a, b = query.split(" AND NOT ")
        return get_docs(index, a) & (all_docs - get_docs(index, b))

    if " AND " in query:
        a, b = query.split(" AND ")
        return get_docs(index, a) & get_docs(index, b)

    if " OR " in query:
        a, b = query.split(" OR ")
        return get_docs(index, a) | get_docs(index, b)

    return get_docs(index, query)

# ======================================================
# OFFLINE TF-IDF
# ======================================================

def compute_idf(index, N):
    return {t: math.log10(N / v["df"]) for t, v in index.items()}

def tfidf(tokens, idf):
    tf = defaultdict(int)
    for t in tokens:
        tf[t] += 1
    return {t: (1 + math.log10(tf[t])) * idf[t] for t in tf if t in idf}

def cosine(v1, v2):
    dot = sum(v1[t] * v2.get(t, 0) for t in v1)
    n1 = math.sqrt(sum(x*x for x in v1.values()))
    n2 = math.sqrt(sum(x*x for x in v2.values()))
    return dot / (n1*n2) if n1 and n2 else 0

def ranked_search(query, doc_vectors, idf):
    qv = tfidf(preprocess(query), idf)
    scores = {}
    for d, dv in doc_vectors.items():
        scores[d] = cosine(qv, dv)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)

# ======================================================
# MAIN
# ======================================================

def main():
    docs, tokenized = load_documents("data")
    index = build_positional_index(tokenized)
    save_index(index)

    # OFFLINE COMPUTATION
    idf = compute_idf(index, len(tokenized))
    doc_vectors = {
        d: tfidf(tokens, idf)
        for d, tokens in tokenized.items()
    }

    all_docs = set(docs.keys())

    # Boolean
    with open("queries.boolean.txt", encoding="utf-8") as q, open("results.boolean.txt", "w") as r:
        for line in q:
            if line.strip():
                qid, query = line.split(maxsplit=1)
                for d in sorted(execute_boolean_query(index, query, all_docs)):
                    r.write(f"{qid},{d}\n")

    # Ranked
    with open("queries.ranked.txt", encoding="utf-8") as q, open("results.ranked.txt", "w") as r:
        for line in q:
            if line.strip():
                qid, query = line.split(maxsplit=1)
                for d, s in ranked_search(query, doc_vectors, idf):
                    if s > 1e-4:
                        r.write(f"{qid},{d},{s:.4f}\n")

if __name__ == "__main__":
    main()
