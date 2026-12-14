import pickle
import string
from pathlib import Path

from nltk.stem import PorterStemmer

from .search_utils import DEFAULT_SEARCH_LIMIT, load_movies


class InvertedIndex:
    def __init__(self) -> None:
        self.index: dict = {}  # maps tokens to sets of document IDs
        self.docmap: dict = {} # maps document IDs to their full document objects

    # Tokenize input text and adds each token and document ID to the index.
    def __add_document(self, doc_id: int, text: str) -> None:
        tokens = tokenize_text(text)
        for token in tokens:
            if token not in self.index:
                self.index[token] = {doc_id}
            else:
                self.index[token].add(doc_id)

    # gets the document IDs for a single preprocessed token and returns as a sorted list
    def get_documents(self, term: str) -> list[int]:
        doc_ids = self.index.get(term, [])
        return sorted(doc_ids)

    # adds each movie to both the index and the docmap
    def build(self) -> None:
        movies = load_movies()
        for movie in movies:
            movie_id = movie["id"]
            title_desc = f"{movie['title']} {movie['description']}"
            self.__add_document(movie_id, title_desc)
            self.docmap[movie_id] = movie

    # saves the index and docmap to disk using pickle
    def save(self) -> None:
        Path("cache").mkdir(exist_ok=True)
        with open("cache/index.pkl", "wb") as index_file:
            pickle.dump(self.index, index_file)
        with open("cache/docmap.pkl", "wb") as docmap_file:
            pickle.dump(self.docmap, docmap_file)

# builds an inverted index and saves to disk
def build_command() -> None:
    inverted_index = InvertedIndex()
    inverted_index.build()
    inverted_index.save()
    docs = inverted_index.get_documents("merida")
    print(f"First document for token 'merida' = {docs[0]}")


def search_command(query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> list:
    movies_dict = load_movies()
    titles_list = []
    query_tokens = tokenize_text(query)
    for movie in movies_dict: 
        title_tokens = tokenize_text(movie["title"])
        if match_tokens(query_tokens, title_tokens):
            titles_list.append(movie["title"])
            if len(titles_list) >= limit:
                break
    return titles_list


def match_tokens(query_tokens: list[str], title_tokens: list[str]) -> bool:
    for q_token in query_tokens: 
        for t_token in title_tokens: 
            if q_token in t_token:
                return True
    return False


def preprocess_text(text: str) -> str:
    text = text.lower()
    translator = str.maketrans('', '', string.punctuation) # maps punctuation marks to None
    text = text.translate(translator) # applies mapping to string to remove punctuation
    return text


def tokenize_text(text: str) -> list[str]:
    text = preprocess_text(text)
    tokens = text.split() # split on all whitespace to create list of words
    stopwords = read_stopwords()
    filtered_tokens = list(filter(lambda word: word not in stopwords, tokens))
    stemmer = PorterStemmer() 
    stemmed_words = []
    for token in filtered_tokens:
        stemmed_words.append(stemmer.stem(token))  # creates stems of words
    return stemmed_words 


def read_stopwords() -> list[str]:
    with open("data/stopwords.txt", "r") as file:
        stop_words = file.read()
        preprocessed = preprocess_text(stop_words)
        return preprocessed.splitlines() # returns a list of words separated by line breaks in the original text

    
    
    

    
