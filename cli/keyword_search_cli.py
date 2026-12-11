import argparse

from lib.keyword_search import search_movie_titles


def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using keywords")
    search_parser.add_argument("query", type=str, help="Search query")

    args = parser.parse_args()

    match args.command:
        case "search":
            movie_titles = search_movie_titles(args.query, 5)
            print(f"Searching for: {args.query}")
            for i, title in enumerate(movie_titles, 1):
                print(f"{i}. {title}")
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
