import json
import os
from typing import TypedDict


class Movie(TypedDict):
    id: int
    title: str
    description: str

BM25_B = 0.75
BM25_K1 = 1.5

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
CACHE_DIR = os.path.join(PROJECT_ROOT, "cache")
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "movies.json")
STOPWORDS_PATH = os.path.join(PROJECT_ROOT, "data", "stopwords.txt")

DEFAULT_SEARCH_LIMIT = 5

'''
Converts json to a python dictionary, and then returns the list of movies as instances 
of the Movie type
'''
def load_movies() -> list[Movie]:
    with open(DATA_PATH, "r") as movies_json:
        movies_dict = json.load(movies_json)
    return movies_dict["movies"] 

