import csv
import math
from collections import Counter
import os

def load_dataset(path="raw_skills.csv"):
    dataset = {}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            role = row["role"].strip()
            skills = [s.strip() for s in row["skills"].split(",") if s.strip()]
            dataset[role] = skills
    return dataset


def build_vocabulary(dataset):
    vocab = set()
    for skills in dataset.values():
        vocab.update(skills)
    return sorted(vocab)


def compute_idf(dataset, vocab):
    n_docs = len(dataset)
    idf = {}
    for term in vocab:
        docs_with_term = sum(1 for skills in dataset.values() if term in skills)
        idf[term] = math.log(n_docs / (docs_with_term + 1)) + 1
    return idf


def tfidf_vector(term_list, vocab, idf):
    counts = Counter(term_list)
    total_terms = len(term_list) if term_list else 1
    vector = []
    for term in vocab:
        tf = counts.get(term, 0) / total_terms
        vector.append(tf * idf.get(term, 0))
    return vector


def cosine_similarity(vec_a, vec_b):
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0  
    return dot / (norm_a * norm_b)


def recommend(user_skills, dataset, top_n=3):
    if len(user_skills) < 3:
        raise ValueError("Please provide at least 3 skills for accurate matching.")

    vocab = build_vocabulary(dataset)
    idf = compute_idf(dataset, vocab)

   
    user_vector = tfidf_vector(user_skills, vocab, idf)

    
    known_skills = [s for s in user_skills if s in vocab]
    if not known_skills:
        print(f"⚠️  None of {user_skills} were recognized. "
              f"Falling back to trending/popular roles.\n")

    
    scores = []
    for role, skills in dataset.items():
        role_vector = tfidf_vector(skills, vocab, idf)
        score = cosine_similarity(user_vector, role_vector)
        scores.append((role, score))

    
    scores.sort(key=lambda x: x[1], reverse=True)

    
    return scores[:top_n]


if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    dataset = load_dataset(os.path.join(BASE_DIR, "raw_skills.csv"))

    print("=" * 55)
    print(" DecodeLabs — Tech Stack Recommender (Project 3)")
    print("=" * 55)

    
    user_skills = ["Python", "Cloud Computing", "Automation"]
    print(f"\nUser skills entered: {user_skills}\n")

    results = recommend(user_skills, dataset, top_n=3)

    print("Top 3 Recommended Career Paths:")
    for rank, (role, score) in enumerate(results, start=1):
        print(f"  {rank}. {role:<25} match score: {score:.2f} ({score*100:.0f}%)")

    print("\n--- Try it yourself ---")
    try:
        raw = input("Enter 3+ skills (comma-separated), or press Enter to skip: ").strip()
        if raw:
            custom_skills = [s.strip() for s in raw.split(",")]
            results = recommend(custom_skills, dataset, top_n=3)
            print("\nTop 3 Recommended Career Paths:")
            for rank, (role, score) in enumerate(results, start=1):
                print(f"  {rank}. {role:<25} match score: {score:.2f} ({score*100:.0f}%)")
    except (EOFError, KeyboardInterrupt):
        pass
