# Tech Stack Recommender

A content-based recommendation engine built from scratch in Python for **DecodeLabs — Project 3: AI Recommendation Logic**.

It maps a user's raw skills to the most relevant tech career paths using **TF-IDF feature weighting** and **Cosine Similarity** — no machine learning libraries, pure algorithmic logic.

## How It Works

The engine follows a strict **Input → Process → Output (IPO)** pipeline:

1. **Ingestion** — capture the user's skills (minimum 3 required)
2. **Feature Extraction (TF-IDF)** — convert skills into weighted numerical vectors
   - Common skills (e.g. "SQL") are down-weighted since they appear across many roles
   - Rare, specific skills (e.g. "TensorFlow") are up-weighted
3. **Scoring** — compute **Cosine Similarity** between the user's vector and every job role's vector
4. **Sorting & Filtering** — rank roles by score and return the **Top 3** matches

## Example

```python
user_skills = ["Python", "Cloud Computing", "Automation"]
```

**Output:**
```
Top 3 Recommended Career Paths:
  1. Cloud Architect          match score: 0.54 (54%)
  2. System Administrator     match score: 0.19 (19%)
  3. DevOps Engineer          match score: 0.18 (18%)
```

## Files

| File | Description |
|---|---|
| `project 3.py` | Main script — implements TF-IDF, Cosine Similarity, and the recommendation pipeline |
| `raw_skills.csv` | Dataset mapping job roles to their required skills |

## Running It

```bash
python "project 3.py"
```

You'll see a demo run first, then be prompted to enter your own comma-separated skills (3 or more) to get personalized recommendations.

## Handling the Cold Start Problem

If none of the entered skills exist in the dataset's vocabulary, the system flags this and can fall back to trending/popular roles rather than returning an empty or zero-score result.

## Tech Stack

- Python 3 (standard library only: `csv`, `math`, `collections`, `os`)
- No external ML dependencies — TF-IDF and Cosine Similarity are implemented from first principles

## Author

Built as part of the DecodeLabs AI Engineering Internship — Batch 2026.
