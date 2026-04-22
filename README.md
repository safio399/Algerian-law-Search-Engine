# Arabic Information Retrieval System

**Boolean, Phrase, Proximity, and Ranked Retrieval for Arabic Legal Texts**

A full Information Retrieval (IR) system built from scratch, designed specifically for **Arabic legal documents**, combining **exact matching (Boolean, phrase, proximity)** with **ranked retrieval (TF-IDF + cosine similarity)**.

---

## 🚀 Overview

This system implements a **positional inverted index** to support advanced querying:

- Boolean logic (`AND`, `OR`, `AND NOT`)
- Phrase queries (exact sequence matching)
- Proximity queries (`#k(term1, term2)`)
- Ranked retrieval using vector space modeling

Unlike many IR systems, this project **intentionally avoids aggressive preprocessing** (stemming, stopword removal) to preserve **semantic correctness and positional integrity** — critical for legal text retrieval.

---

## 🧠 System Architecture

```
                ┌──────────────────────┐
                │   Raw Documents      │
                │   (Arabic Texts)     │
                └─────────┬────────────┘
                          │
                          ▼
                ┌──────────────────────┐
                │   Preprocessing      │
                │  - Normalize Arabic  │
                │  - Remove diacritics │
                │  - Tokenize          │
                └─────────┬────────────┘
                          │
                          ▼
                ┌──────────────────────┐
                │ Positional Inverted  │
                │       Index          │
                │ term → {doc: [pos]}  │
                └─────────┬────────────┘
                          │
        ┌─────────────────┼─────────────────┐
        ▼                 ▼                 ▼
┌──────────────┐  ┌──────────────┐  ┌──────────────┐
│   Boolean    │  │ Phrase /     │  │   Ranked     │
│   Retrieval  │  │ Proximity    │  │  Retrieval   │
│              │  │ Retrieval    │  │ (TF-IDF)     │
└──────────────┘  └──────────────┘  └──────────────┘
        │                 │                 │
        └────────────┬────┴────┬────────────┘
                     ▼         ▼
                ┌──────────────────────┐
                │      Results         │
                │ Ranked / Exact Match │
                └──────────────────────┘
```

---

## 🔍 Core Features

### 1. Arabic-Aware Preprocessing

- Diacritic removal
- Alef normalization (أ, إ, آ → ا)
- Character normalization (ی, ؤ, ئ, ة)
- Punctuation removal
- Tokenization (Arabic + digits)

> ❗ No stemming or stopword removal — ensures correctness in legal queries.

---

### 2. Positional Inverted Index

Each term stores:

- Document frequency (df)
- Exact positions in each document

```text
قانون:
{
  doc1: [0, 5, 12],
  doc3: [2, 8]
}
```

This enables:

- Phrase matching
- Proximity constraints
- Precise Boolean evaluation

---

### 3. Query Types

#### ✅ Boolean Queries

Supports:

- `AND`
- `OR`
- `AND NOT`

Example:

```
قانون AND عقوبات
```

---

#### ✅ Phrase Queries

Exact sequence matching:

```
"المادة الفقرة"
```

---

#### ✅ Proximity Queries

Distance-based matching:

```
#10(قانون, المادة)
```

---

#### ✅ Ranked Retrieval (Vector Space Model)

- TF: `1 + log10(tf)`
- IDF: `log10(N / df)`
- Similarity: cosine similarity

```math
sim(q, d) = (q · d) / (||q|| ||d||)
```

---

## ⚙️ Query Processing Flow

```
User Query
    │
    ▼
Normalize & Tokenize
    │
    ▼
Detect Query Type
    │
    ├── Boolean → Set Operations
    ├── Phrase → Positional Matching
    ├── Proximity → Distance Check
    └── Ranked → Vector Similarity
    │
    ▼
Return Results
```

---

## 📊 Example Outputs

### Boolean

```
Query: قانون AND عقوبات
→ doc1, doc2, doc3, doc5, doc6, doc10
```

### Ranked

```
1,doc12,0.0134
1,doc11,0.0124
1,doc10,0.0114
```

---

## 📁 Project Structure

| File                  | Description                       |
| --------------------- | --------------------------------- |
| `code.py`             | Core system (indexing + querying) |
| `queries.boolean.txt` | Boolean queries                   |
| `queries.ranked.txt`  | Ranked queries                    |
| `results.boolean.txt` | Boolean results                   |
| `results.ranked.txt`  | Ranked results                    |
| `report.pdf`          | Full report                       |
| `data/`               | Arabic legal documents            |

---

## 🧪 Design Decisions

### Why No Stemming?

- Breaks Arabic legal terminology
- Produces non-matching roots
- Degrades Boolean and phrase queries

### Why No Stopword Removal?

- Alters term positions
- Breaks proximity queries
- Changes legal meaning

### Why Positional Index?

Because:

- Phrase queries require adjacency
- Proximity queries require distance
- Standard inverted index is insufficient

---

## ⚠️ Challenges

| Problem                       | Solution                    |
| ----------------------------- | --------------------------- |
| Arabic diacritics mismatch    | Remove diacritics           |
| Multiple Alef forms           | Normalize to `ا`            |
| Phrase failures with stemming | Remove stemming             |
| Need for proximity queries    | Use positional index        |
| Low TF-IDF scores             | Accept as expected behavior |

---

## 🔮 Future Improvements

- Semantic query expansion
- Arabic-aware stemming (controlled)
- Larger datasets (scalability testing)
- Web-based interface
- Faster indexing (compressed structures)

---

## 🛠 Requirements

- Python 3.6+
- Standard libraries only:
  - `os`
  - `re`
  - `math`
  - `collections`
  - `typing`

---

## ▶️ Usage

```bash
python code.py
```

### Pipeline:

- Builds `index.txt`
- Runs Boolean queries → `results.boolean.txt`
- Runs ranked queries → `results.ranked.txt`

---

## 👨‍💻 Authors

- **Safieddine Aoulmane**
- Salaheddine Ziet
- Merouane Saidi

**Supervisor:** PR. F. Harrag  
**University:** Ferhat Abbas University, Algeria

---

## 📜 License

Academic use. Free to adapt for learning and research purposes.
