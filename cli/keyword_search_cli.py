import argparse

from lib.keyword_search import build_command, search_command


def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using keywords")
    search_parser.add_argument("query", type=str, help="Search query")
    subparsers.add_parser("build", help="Build an inverted index from the data")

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
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
