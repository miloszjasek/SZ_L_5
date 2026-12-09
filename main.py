"""
Analysis of Amazon reviews of a single book (Amazon Reviews 2023, Books) with NLTK.

Input: book_reviews.parquet (created by extract.py - reviews of one book).

Steps (as in the assignment):
  1. Text preprocessing: lowercase, tokenization, punctuation removal,
     stopword removal
  2. Most frequent words (all reviews, low ratings, high ratings)
  3. N-grams (bigrams and trigrams) for low and high ratings
  4. Sentiment analysis (VADER) compared with the star ratings
  5. Charts saved as PNG files

Usage:
  pip install nltk pandas matplotlib duckdb
  python main.py
"""

import glob
import html
import re
import string
import sys

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nltk
import pandas as pd
from nltk import FreqDist, ngrams
from nltk.corpus import stopwords
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.tokenize import word_tokenize


REVIEWS_PARQUET_FILE = "book_reviews.parquet"
META_PARQUET_FILE = "book_reviews_meta.parquet"
PARENT_ASIN = "1338099132"
META_GLOB = "books_meta/data/*.parquet"
MAX_REVIEWS = 10000
MIN_TEXT_LENGTH = 0
LOW_RATING = 2
HIGH_RATING = 4
EXTRA_STOPWORDS = {"book", "books", "read", "reading", "one", "would", "could"}



def load_reviews():
    """Load the reviews of one book from the parquet file."""
    try:
        return duckdb.sql(f"SELECT * FROM '{REVIEWS_PARQUET_FILE}'").df()
    except Exception as error:
        sys.exit(
            f"Could not read {REVIEWS_PARQUET_FILE} ({error}).\n"
            "Run extract.py first to create it."
        )

def load_meta():
    """Load the meta data of the book from the parquet file."""
    try:
        return duckdb.sql(f"SELECT * FROM '{META_PARQUET_FILE}'").df()
    except Exception as error:
        sys.exit(
            f"Could not read {META_PARQUET_FILE} ({error}).\n"
            "Run extract.py first to create it."
        )

def prepare_nltk():
    for resource in ["punkt", "punkt_tab", "stopwords", "vader_lexicon"]:
        nltk.download(resource, quiet=True)


def build_stopwords():
    stop = set(stopwords.words("english"))
    stop -= {"not", "no", "nor", "never"}
    stop |= EXTRA_STOPWORDS
    return stop


def clean_text(text, stop):
    """Turn a review into a list of clean words."""
    text = html.unescape(str(text))
    text = re.sub(r"<br\s*/?>", " ", text)
    text = text.lower()
    tokens = word_tokenize(text)
    tokens = ["not" if t == "n't" else t for t in tokens]
    tokens = [t for t in tokens if t not in string.punctuation]
    tokens = [t for t in tokens if t.isalpha()]
    tokens = [t for t in tokens if t not in stop]
    return tokens


def word_frequencies(token_lists):
    return FreqDist([t for tokens in token_lists for t in tokens])


def top_ngrams(token_lists, n, top=15):
    """Count n-grams inside each review separately, so the end of one review
    is never glued to the beginning of the next one."""
    grams = []
    for tokens in token_lists:
        grams.extend(ngrams(tokens, n))
    return [(" ".join(g), c) for g, c in FreqDist(grams).most_common(top)]


def distinctive_words(fd_a, fd_b, min_count=10, top=20):
    """Words clearly more frequent in group A than in group B.
    Result: (word, count in A, count in B, how many times more frequent in A)."""
    total_a = sum(fd_a.values())
    total_b = sum(fd_b.values())
    result = []
    for word, count_a in fd_a.items():
        if count_a < min_count:
            continue
        rel_a = count_a / total_a
        rel_b = (fd_b.get(word, 0) + 0.5) / total_b  # +0.5 avoids division by zero
        result.append((word, count_a, fd_b.get(word, 0), rel_a / rel_b))
    result.sort(key=lambda x: x[3], reverse=True)
    return result[:top]


def show_list(title, items):
    print(f"\n{title}")
    for item, count in items:
        print(f"  {item:<30} {count}")

def plot_rating_distribution(df):
    counts = df["rating"].round().astype(int).value_counts().sort_index()
    plt.figure(figsize=(6, 4))
    plt.bar(counts.index.astype(str), counts.values)
    plt.title("Rating distribution (rating column, Review table)")
    plt.xlabel("Stars")
    plt.ylabel("Number of reviews")
    plt.tight_layout()
    plt.savefig("rating_distribution.png", dpi=150)
    plt.close()


def plot_top_words(fd_low, fd_high):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, fd, title in [
        (axes[0], fd_low, f"Most frequent words: ratings <= {LOW_RATING}"),
        (axes[1], fd_high, f"Most frequent words: ratings >= {HIGH_RATING}"),
    ]:
        top = fd.most_common(15)[::-1]
        ax.barh([w for w, _ in top], [c for _, c in top])
        ax.set_title(title)
    plt.tight_layout()
    plt.savefig("top_words.png", dpi=150)
    plt.close()


def plot_sentiment(df):
    means = df.groupby(df["rating"].round().astype(int))["sentiment"].mean()
    plt.figure(figsize=(6, 4))
    plt.bar(means.index.astype(str), means.values)
    plt.axhline(0, color="black", linewidth=0.8)
    plt.title("Mean VADER sentiment vs. stars")
    plt.xlabel("Stars")
    plt.ylabel("Mean compound score (-1 to 1)")
    plt.tight_layout()
    plt.savefig("sentiment_vs_rating.png", dpi=150)
    plt.close()


# ----------------------------------------------------------------------
# MAIN PROGRAM
# ----------------------------------------------------------------------
def main():
    prepare_nltk()
    stop = build_stopwords()

    df = load_reviews()
    df = df.dropna(subset=["text", "rating"])
    df = df[df["text"].astype(str).str.len() >= MIN_TEXT_LENGTH]
    df = df.head(MAX_REVIEWS).reset_index(drop=True)

    meta_df = load_meta()
    title = meta_df["title"].iloc[0] if not meta_df["title"].empty else None
    meta_avg = meta_df["average_rating"].iloc[0] if not meta_df["average_rating"].empty else None
    meta_count = meta_df["rating_number"].iloc[0] if not meta_df["rating_number"].empty else None

    print("=" * 60)
    print("REVIEW ANALYSIS (Amazon Reviews 2023, Books)")
    print("=" * 60)
    if title:
        print(f"Title (Meta table): {title}")
        print(f"Average rating on Amazon (Meta table): {meta_avg}, number of ratings: {meta_count}")
    print(f"Number of analyzed reviews: {len(df)}")

    plot_rating_distribution(df)

    print("\nCleaning and tokenizing the texts...")
    df["tokens"] = df["text"].apply(lambda t: clean_text(t, stop))

    low = df[df["rating"] <= LOW_RATING]
    high = df[df["rating"] >= HIGH_RATING]
    print(f"\nLow-rated reviews (<= {LOW_RATING}): {len(low)} ({100 * len(low) / len(df):.1f}%)")
    print(f"High-rated reviews (>= {HIGH_RATING}): {len(high)} ({100 * len(high) / len(df):.1f}%)")

    fd_all = word_frequencies(df["tokens"])
    fd_low = word_frequencies(low["tokens"])
    fd_high = word_frequencies(high["tokens"])

    show_list("MOST FREQUENT WORDS - all reviews:", fd_all.most_common(25))
    show_list(f"MOST FREQUENT WORDS - ratings <= {LOW_RATING}:", fd_low.most_common(25))
    show_list(f"MOST FREQUENT WORDS - ratings >= {HIGH_RATING}:", fd_high.most_common(25))

    for n, name in [(2, "BIGRAMS"), (3, "TRIGRAMS")]:
        if len(low) >= 10:
            show_list(f"{name} - ratings <= {LOW_RATING}:", top_ngrams(low["tokens"], n))
        if len(high) >= 10:
            show_list(f"{name} - ratings >= {HIGH_RATING}:", top_ngrams(high["tokens"], n))
    show_list("BIGRAMS - all reviews:", top_ngrams(df["tokens"], 2, 20))

if __name__ == "__main__":
    main()