import argparse

from lib.keyword_search import (
    build_command,
    idf_command,
    search_command,
    tf_command,
    tfidf_command,
)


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
            print(f"Counting the number of times{args.term} appears in document ID: {args.doc_id} ...")
            term_freq = tf_command(args.doc_id, args.term)
            print(f"Frequency of {args.term} in document {args.doc_id}: {term_freq}")
        case "idf":
            print(f"Calculating IDF score for term {args.term} ...")
            idf = idf_command(args.term)
            print(f"Inverse document frequency of '{args.term}': {idf:.2f}")
        case "tfidf":
            print(
                f"Calculating TF-IDF score for term {args.term} for document ID: {args.doc_id} ..."
            )
            tf_idf=tfidf_command(args.doc_id, args.term)
            print(
                f"TF-IDF score of '{args.term}' in document '{args.doc_id}': {tf_idf:.2f}"
            )
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
