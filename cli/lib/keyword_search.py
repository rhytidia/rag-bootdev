import math
import os
import pickle
import string
from collections import Counter, defaultdict
from pathlib import Path

from nltk.stem import PorterStemmer

from .search_utils import (
    BM25_B,
    BM25_K1,
    CACHE_DIR,
    DEFAULT_SEARCH_LIMIT,
    STOPWORDS_PATH,
    Movie,
    load_movies,
)


class InvertedIndex:
    def __init__(self) -> None:
        self.index: defaultdict[str, set] = defaultdict(set)  # maps tokens to sets of document IDs
        self.index_path = os.path.join(CACHE_DIR, "index.pkl")
        self.docmap: dict[int, Movie] = {} # maps document IDs to their full document objects
        self.docmap_path = os.path.join(CACHE_DIR, "docmap.pkl")
        self.term_frequencies: defaultdict[int, Counter] = defaultdict(Counter) # maps document IDs to Counter objects, where Counters are token: count
        self.tf_path = os.path.join(CACHE_DIR, "term_frequencies.pkl")
        self.doc_lengths: dict[int, int] = {} # maps doc_ids to num tokens in that doc
        self.doc_lengths_path = os.path.join(CACHE_DIR, "doc_lengths.pkl")

    # tokenizes input text and adds each token and document ID to the index. Also counts the number of times 
    # each token appears in a doc_id, and updates self.term_frequencies with the count.
    def __add_document(self, doc_id: int, text: str) -> None:
        tokens = tokenize_text(text)
        for token in set(tokens): # to avoid trying to add repeated tokens
            self.index[token].add(doc_id) 
        # updates the count of each token in the counter
        self.term_frequencies[doc_id].update(tokens)
        self.doc_lengths[doc_id] = len(tokens) # total num tokens in the doc

    def __get_avg_doc_length(self) -> float:
        num_docs = len(self.doc_lengths)
        if not num_docs:
            return 0.0
        total_doc_lengths = sum(self.doc_lengths.values())
        return total_doc_lengths / num_docs
            
    # gets the document IDs for a single preprocessed token 
    def get_documents(self, term: str) -> list[int]:
        doc_ids = self.index.get(term, [])
        return sorted(doc_ids)

    # returns how many times a token appears in a given document: higher frequency may be more important if IDF is also high
    def get_tf(self, doc_id: int, term: str) -> int:
        return self.term_frequencies[doc_id][term]
    
    # returns an inverse document frequency score for the given term: higher scores for terms that are rarer across all documents
    def get_idf(self, term: str) -> float:
        doc_count = len(self.docmap) # total num docs
        term_match_count = len(self.index[term]) # num documents where the term is found
        return math.log((doc_count + 1) /  (term_match_count + 1))

    # returns tf-idf score: the higher the score, the more likely the term is to be important to the document's content
    def get_tf_idf(self, doc_id: int, term: str) -> float:
        tf = self.get_tf(doc_id, term)
        idf = self.get_idf(term)
        return tf * idf
    
    # returns a more stable IDF score
    def get_bm25_idf(self, term: str) -> float:
        doc_count = len(self.docmap)
        term_match_count = len(self.index[term]) 
        return math.log((doc_count - term_match_count + 0.5) / (term_match_count + 0.5) + 1)

    # returns improved term frequency with term frequency saturation and length normalization
    def get_bm25_tf(self, doc_id, term, k1=BM25_K1, b=BM25_B) -> float:
        term_freq = self.get_tf(doc_id, term)
        doc_length = self.doc_lengths[doc_id]
        avg_doc_length = self.__get_avg_doc_length()
        length_norm = 1 - b + b * (doc_length / avg_doc_length)
        return (term_freq * (k1 + 1)) / (term_freq + k1 * length_norm)

    # improved version of TF-IDF score calculation above
    def bm25(self, doc_id: int, term: str) -> float:
        bm25_tf = self.get_bm25_tf(doc_id, term)
        bm25_idf = self.get_bm25_idf(term)
        return bm25_tf * bm25_idf

    def bm25_search(self, query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> list:
        tokenized_query = tokenize_text(query)
        bm25_scores: dict[int, float] = {} # maps doc IDs to bm25 score for each doc
        for doc_id in self.docmap:
            doc_running_score = 0
            for q_token in tokenized_query:
                query_bm25 = self.bm25(doc_id, q_token)
                doc_running_score += query_bm25
            bm25_scores[doc_id] = doc_running_score
        # sort the dictionary by values descending; `sorted` returns list of tuples
        sorted_scores = sorted(bm25_scores.items(), key=lambda item: item[1], reverse=True)
        results_list = []
        for id, score in sorted_scores[:limit]:
            movie = self.docmap[id]
            result = {
                "id": movie["id"],
                "title": movie["title"],
                "description": movie["description"],
                "score": score
            }
            results_list.append(result)
        return results_list
    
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
        Path(CACHE_DIR).mkdir(exist_ok=True)
        with open(self.index_path, "wb") as index_file:
            pickle.dump(self.index, index_file)
        with open(self.docmap_path, "wb") as docmap_file:
            pickle.dump(self.docmap, docmap_file)
        with open(self.tf_path, "wb") as freq_file:
            pickle.dump(self.term_frequencies, freq_file)
        with open(self.doc_lengths_path, "wb") as doc_lengths_file:
            pickle.dump(self.doc_lengths,doc_lengths_file)

    # loads the inverted index from disk 
    def load(self):
        try:
            with open(self.index_path, "rb") as index_file:
                self.index = pickle.load(index_file)
        except FileNotFoundError:
            print("Index file not found at cache/index.pkl")
        try:
            with open(self.docmap_path, "rb") as docmap_file:
                self.docmap = pickle.load(docmap_file)
        except FileNotFoundError:
            print("Docmap file not found at cache/docmap.pkl")
        try:
            with open(self.tf_path, "rb") as freq_file:
                self.term_frequencies = pickle.load(freq_file)
        except FileNotFoundError:
            print("Term frequencies file not found at cache/term_frequencies.pkl")
        try:
            with open(self.doc_lengths_path, "rb") as doc_lengths_file:
                self.doc_lengths = pickle.load(doc_lengths_file)
        except FileNotFoundError:
            print("Document lengths file not found at cache/doc_lengths.pkl")

    
def bm25_idf_command(term) -> float:
    inverted_idx = InvertedIndex()
    inverted_idx.load()
    tokenized_term = tokenize_term(term)
    return inverted_idx.get_bm25_idf(tokenized_term)

def bm25_tf_command(doc_id, term, k1=BM25_K1, b=BM25_B) -> float:
    inverted_idx = InvertedIndex()
    inverted_idx.load()
    tokenized_term = tokenize_term(term)
    return inverted_idx.get_bm25_tf(doc_id, tokenized_term, k1, b)

def bm25search_command(query, limit=DEFAULT_SEARCH_LIMIT):
    inverted_idx = InvertedIndex()
    inverted_idx.load()
    return inverted_idx.bm25_search(query, limit)
    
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
    results_list: list[Movie] = []
    seen: set[int] = set()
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
    with open(STOPWORDS_PATH, "r") as file:
        stop_words = file.read()
        preprocessed = preprocess_text(stop_words)
        return preprocessed.splitlines() # returns a list of words separated by line breaks in the original text

def tokenize_term(term: str) -> str:
    token = tokenize_text(term)
    if len(token) != 1:
        raise ValueError("term was not tokenized into a single token")
    return token[0]
    