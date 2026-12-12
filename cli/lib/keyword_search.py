import string

from nltk.stem import PorterStemmer

from .search_utils import DEFAULT_SEARCH_LIMIT, movies_json_to_dict


def search_movie_titles(query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> list:
    movies_dict = movies_json_to_dict()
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

    
    
    

    
