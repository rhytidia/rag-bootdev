import json

DEFAULT_SEARCH_LIMIT = 5

def movies_json_to_dict() -> dict:
    with open("data/movies.json", "r") as movies_json:
        movies_dict = json.load(movies_json)
    return movies_dict["movies"]

