from lib.search_utils import movies_json_to_dict


def search_movie_titles(query: str, limit: int) -> list:
    movies_dict = movies_json_to_dict()
    search_query = query
    titles_list = []
    for movie in movies_dict:
        if search_query in movie["title"]:
            titles_list.append(movie["title"])
            if len(titles_list) >= limit:
                break
    return titles_list
    
