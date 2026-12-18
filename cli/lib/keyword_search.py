import math
import pickle
import string
from collections import Counter, defaultdict
from pathlib import Path

from nltk.stem import PorterStemmer

from .search_utils import DEFAULT_SEARCH_LIMIT, Movie, load_movies


class InvertedIndex:
    def __init__(self) -> None:
        self.index: defaultdict[str, set] = defaultdict(set)  # maps tokens to sets of document IDs
        self.docmap: dict[int, Movie] = {} # maps document IDs to their full document objects
        self.term_frequencies: defaultdict[int, Counter] = defaultdict(Counter) # maps document IDs to Counter objects, where Counters are token: count

    # tokenizes input text and adds each token and document ID to the index. Also counts the number of times 
    # each token appears in a doc_id, and updates self.term_frequencies with the count.
    def __add_document(self, doc_id: int, text: str) -> None:
        tokens = tokenize_text(text)
        for token in set(tokens): # to avoid trying to add repeated tokens
            self.index[token].add(doc_id) 
        # updates the count of each token in the counter
        self.term_frequencies[doc_id].update(tokens)
            
    # gets the document IDs for a single preprocessed token 
    def get_documents(self, term: str) -> list[int]:
        doc_ids = self.index.get(term, [])
        return sorted(doc_ids)

    # returns how many times a token appears in a doc_id
    def get_tf(self, doc_id: int, term: str) -> int:
        return self.term_frequencies[doc_id][term]
    
    # returns an inverse document frequency score for the given term
    def get_idf(self, term: str) -> float:
        total_doc_count = len(self.docmap)
        term_match_doc_count = len(self.index[term])
        return math.log((total_doc_count + 1) /  (term_match_doc_count + 1))

    # returns tf-idf score to help find best matches
    def get_tf_idf(self, doc_id: int, term: str) -> float:
        tf = self.get_tf(doc_id, term)
        idf = self.get_idf(term)
        return tf * idf

    # builds inverted index by adding each movie to both the index and the docmap
    def build(self) -> None:
        movies = load_movies()
        for movie in movies:
            movie_id = movie["id"]
            title_desc = f"{movie['title']} {movie['description']}"
            self.docmap[movie_id] = movie
            self.__add_document(movie_id, title_desc)
            
    # saves the index and docmap to disk
    def save(self) -> None:
        Path("cache").mkdir(exist_ok=True)
        with open("cache/index.pkl", "wb") as index_file:
            pickle.dump(self.index, index_file)
        with open("cache/docmap.pkl", "wb") as docmap_file:
            pickle.dump(self.docmap, docmap_file)
        with open("cache/term_frequencies.pkl", "wb") as freq_file:
            pickle.dump(self.term_frequencies, freq_file)

    # loads the inverted index from disk 
    def load(self):
        try:
            with open("cache/index.pkl", "rb") as index_file:
                self.index = pickle.load(index_file)
        except FileNotFoundError:
            print("Index file not found at cache/index.pkl")
        try:
            with open("cache/docmap.pkl", "rb") as docmap_file:
                self.docmap = pickle.load(docmap_file)
        except FileNotFoundError:
            print("Docmap file not found at cache/docmap.pkl")
        try:
            with open("cache/term_frequencies.pkl", "rb") as freq_file:
                self.term_frequencies = pickle.load(freq_file)
        except FileNotFoundError:
            print("Term frequencies file not found at cache/term_frequencies.pkl")


def build_command() -> None:
    inverted_index = InvertedIndex()
    inverted_index.build()
    inverted_index.save()

def idf_command(term) -> float:
    inverted_idx = InvertedIndex()
    inverted_idx.load()
    tokenized_term = tokenize_term(term)
    return inverted_idx.get_idf(tokenized_term)
    
def search_command(query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> list[Movie]:
    inverted_idx = InvertedIndex()
    inverted_idx.load()
    results_list = []
    seen = set()
    query_tokens = tokenize_text(query)
    for q_token in query_tokens:
        # get document IDs for docs where query token is found
        matching_doc_ids = inverted_idx.get_documents(q_token)
        # Look up each doc_id as key in the docmap dictionary and retrieve the full movie object
        for doc_id in matching_doc_ids:
            if doc_id in seen:
                continue
            seen.add(doc_id)
            movie = inverted_idx.docmap[doc_id] 
            results_list.append(movie)
            if len(results_list) >= limit:
                return results_list
    return results_list

# tokenizes the inputted term, pulls the single token out of that list and checks its frequency in the inputted document id
def tf_command(doc_id: int, term: str) -> int:
    inverted_idx = InvertedIndex()
    inverted_idx.load()
    tokenized_term = tokenize_term(term)
    return inverted_idx.get_tf(doc_id, tokenized_term)

def tfidf_command(doc_id: int, term: str) -> float:
    inverted_idx = InvertedIndex()
    inverted_idx.load()
    tokenized_term = tokenize_term(term)
    return inverted_idx.get_tf_idf(doc_id, tokenized_term)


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

def tokenize_term(term: str) -> str:
    token = tokenize_text(term)
    if len(token) != 1:
        raise ValueError("term was not tokenized into a single token")
    return token[0]
    