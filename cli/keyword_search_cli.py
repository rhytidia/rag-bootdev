import argparse

from lib.keyword_search import (
    bm25_idf_command,
    bm25_tf_command,
    bm25search_command,
    build_command,
    idf_command,
    search_command,
    tf_command,
    tfidf_command,
)
from lib.search_utils import BM25_B, BM25_K1, DEFAULT_SEARCH_LIMIT


def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using keywords")
    search_parser.add_argument("query", type=str, help="Search query")
    subparsers.add_parser("build", help="Build an inverted index from the data")
    tf_parser = subparsers.add_parser("tf", help="Count how many times a term appears in a document")
    tf_parser.add_argument("doc_id", type=int, help="Document ID" )
    tf_parser.add_argument("term", type=str, help="Term to count")
    idf_parser = subparsers.add_parser("idf", help="Get inverse document frequency score")
    idf_parser.add_argument("term", type=str, help="Term to get IDF score for")
    tfidf_parser = subparsers.add_parser("tfidf", help="Get TF-IDF score for a term in a document")
    tfidf_parser.add_argument("doc_id", type=int, help="Document ID")
    tfidf_parser.add_argument("term", type=str, help="Term to get TF-IDF score for")
    bm25_idf_parser = subparsers.add_parser("bm25idf", help="Get BM25 IDF score for a given term")
    bm25_idf_parser.add_argument("term", type=str, help="Term to get BM25 IDF score for")
    bm25_tf_parser = subparsers.add_parser("bm25tf", help="Get BM25 TF score for a given document ID and term")
    bm25_tf_parser.add_argument("doc_id", type=int, help="Document ID")
    bm25_tf_parser.add_argument("term", type=str, help="Term to get BM25 TF score for")
    bm25_tf_parser.add_argument("k1", type=float, nargs="?", default=BM25_K1, help="Tunable BM25 K1 parameter")
    bm25_tf_parser.add_argument("b", type=float, nargs="?", default=BM25_B, help="Tunable BM25 b parameter")
    bm25search_parser = subparsers.add_parser("bm25search", help="Search movies using full BM25 scoring")
    bm25search_parser.add_argument("query", type=str, help="Search query")
    bm25search_parser.add_argument("--limit", type=int, nargs="?", default=DEFAULT_SEARCH_LIMIT, help="Max number of results to display")

    args = parser.parse_args()

    match args.command:
        case "build":
            print("Building an inverted index ...")
            build_command()
            print("Inverted index has been built.")
        case "search":
            results = search_command(args.query)
            print(f"Searching for: {args.query}")
            for i, result in enumerate(results, 1):
                print(f"{i}. {result["id"]}: {result["title"]}")
        case "tf":
            term_freq = tf_command(args.doc_id, args.term)
            print(f"Frequency of {args.term} in document {args.doc_id}: {term_freq}")
        case "idf":
            idf = idf_command(args.term)
            print(f"Inverse document frequency of '{args.term}': {idf:.2f}")
        case "tfidf":
            tf_idf = tfidf_command(args.doc_id, args.term)
            print(
                f"TF-IDF score of '{args.term}' in document '{args.doc_id}': {tf_idf:.2f}"
            )
        case "bm25idf":
            bm25_idf = bm25_idf_command(args.term)
            print(f"BM25 IDF score of '{args.term}': {bm25_idf:.2f}")
        case "bm25tf":
            bm25_tf = bm25_tf_command(args.doc_id, args.term, args.k1, args.b)
            print(f"BM25 TF score for '{args.term}' in document '{args.doc_id}': {bm25_tf:.2f}")
        case "bm25search":
            print("Searching for:", args.query)
            results = bm25search_command(args.query, args.limit)
            for i, result in enumerate(results, 1):
                print(f"{i}. ({result['id']}) {result['title']} - Score: {result['score']:.2f}")
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
