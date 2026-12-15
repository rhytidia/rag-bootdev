import json
from typing import TypedDict


class Movie(TypedDict):
    id: int
    title: str
    description: str

DEFAULT_SEARCH_LIMIT = 5

'''
Converts json to a python dictionary, and then returns the list of movies as instances 
of the Movie type
'''
def load_movies() -> list[Movie]:
    with open("data/movies.json", "r") as movies_json:
        movies_dict = json.load(movies_json)
    return movies_dict["movies"] 

