import string

from lib.search_utils import movies_json_to_dict


def search_movie_titles(query: str, limit: int) -> list:
    movies_dict = movies_json_to_dict()
    titles_list = []
    for movie in movies_dict: 
        query_tokens = preprocess_text(query) 
        title_tokens = preprocess_text(movie["title"])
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

def preprocess_text(text: str) -> list[str]:
    text = text.lower()
    translator = str.maketrans('', '', string.punctuation) # maps punctuation marks to None
    text = text.translate(translator) # applies mapping to string
    tokenized = text.split() # split on all whitespace to create list of words
    return tokenized
    
