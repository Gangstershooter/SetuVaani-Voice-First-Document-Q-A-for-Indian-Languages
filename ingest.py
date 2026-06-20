"""Build (or rebuild) the local semantic index from a corpus directory.

Usage:
    python ingest.py --corpus data/corpus/ --index data/index/
"""
import argparse

from app.rag import RagIndex


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the SetuVaani RAG index.")
    ap.add_argument("--corpus", default="data/corpus/", help="Folder of .txt/.md/.pdf docs")
    ap.add_argument("--index", default="data/index/", help="Where to write the index")
    args = ap.parse_args()

    print(f"Loading and embedding documents from {args.corpus} …")
    idx = RagIndex().build(args.corpus)
    idx.save(args.index)
    print(f"Done: indexed {len(idx.chunks)} chunks -> {args.index}")


if __name__ == "__main__":
    main()
