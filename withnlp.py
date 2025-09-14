import numpy as np
import nltk
import string
import random
import requests
import os
from dotenv import load_dotenv
import json
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from collections import Counter


# Download required NLTK resources
nltk.download('punkt', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('vader_lexicon', quiet=True)
nltk.download('omw-1.4', quiet=True)
nltk.download('all')

# Load environment variables from .env file
load_dotenv()

# TMDb API configuration
TMDB_API_KEY = os.getenv('TMDB_API_KEY') 
TMDB_BASE_URL = "https://api.themoviedb.org/3"

# Read and process the movie data
try:
    with open('paste.txt', 'r', errors='ignore') as f:
        raw_doc = f.read().lower()
except FileNotFoundError:
    print("Warning: paste.txt file not found, using limited knowledge base")
    raw_doc = "Movies are a type of visual art that uses images and sounds to tell stories or teach people something."

# Tokenization
sentence_tokens = nltk.sent_tokenize(raw_doc)
word_tokens = nltk.word_tokenize(raw_doc)

# Lemmatization
lemmer = nltk.stem.WordNetLemmatizer()
def LemTokens(tokens):
    return [lemmer.lemmatize(token) for token in tokens]

remove_punc_dict = dict((ord(punct), None) for punct in string.punctuation)
def LemNormalize(text):
    return LemTokens(nltk.word_tokenize(text.lower().translate(remove_punc_dict)))

# Get stopwords
stopwords = nltk.corpus.stopwords.words('english')

# Create a dictionary of movie genres and their descriptions
movie_genres = {
    'action': 'Action movies have a lot of exciting effects like explosions, stunts, fights, and car chases.',
    'adventure': 'Adventure movies usually have a hero who goes on a journey to fight big challenges.',
    'animation': 'Animated movies use drawn images like cartoons to tell a story.',
    'comedy': 'Comedies are movies about funny scenarios that make the audience laugh.',
    'crime': 'Crime movies focus on criminal acts and the justice system.',
    'documentary': 'Documentaries are non-fiction movies about real people and real events.',
    'drama': 'Dramas are serious movies often about people facing challenges or making big decisions.',
    'family': 'Family movies are made to be appropriate for children to watch.',
    'fantasy': 'Fantasy movies include magical and impossible things that real humans cannot do.',
    'history': 'History movies tell stories about real historical events.',
    'horror': 'Horror movies use fear to excite the audience with scary situations and monsters.',
    'music': 'Music movies are centered around music and musical performances.',
    'mystery': 'Mystery movies focus on solving a crime or uncovering secrets.',
    'romance': 'Romance movies focus on love stories and relationships.',
    'science fiction': 'Science fiction movies involve fictional science and technology not yet possible in real life.',
    'thriller': 'Thrillers are about mysteries or strange events that need to be solved, often with plot twists.',
    'war': 'War movies focus on warfare and combat scenes, usually set in the 20th century.',
    'western': 'Western movies tell stories about cowboys in the American West in the 1870s and 1880s.'
}

# TMDb genre IDs mapping
tmdb_genre_ids = {
    28: 'action',
    12: 'adventure',
    16: 'animation',
    35: 'comedy',
    80: 'crime',
    99: 'documentary',
    18: 'drama',
    10751: 'family',
    14: 'fantasy',
    36: 'history',
    27: 'horror',
    10402: 'music',
    9648: 'mystery',
    10749: 'romance',
    878: 'science fiction',
    53: 'thriller',
    10752: 'war',
    37: 'western'
}

# Create training data for intent classification
intent_examples = [
    # Greeting intents
    ("hello there", "greeting"),
    ("hi", "greeting"),
    ("hey how are you", "greeting"),
    ("good morning", "greeting"),
    ("what's up", "greeting"),
    ("howdy", "greeting"),
    
    # Movie recommendation intents
    ("recommend me a movie", "recommendation"),
    ("what should I watch tonight", "recommendation"),
    ("suggest a good movie", "recommendation"),
    ("I need a movie recommendation", "recommendation"),
    ("what are some good films to watch", "recommendation"),
    ("any movie suggestions", "recommendation"),
    
    # Genre recommendation intents
    ("recommend an action movie", "genre_recommendation"),
    ("suggest a comedy", "genre_recommendation"),
    ("I want to watch a horror film", "genre_recommendation"),
    ("what's a good sci-fi movie", "genre_recommendation"),
    ("any good rom-coms", "genre_recommendation"),
    ("show me some good documentaries", "genre_recommendation"),
    
    # Movie search intents
    ("search for Inception", "movie_search"),
    ("find The Matrix", "movie_search"),
    ("lookup Star Wars", "movie_search"),
    ("do you know about Pulp Fiction", "movie_search"),
    ("find information on Titanic", "movie_search"),
    ("tell me about The Godfather", "movie_search"),
    
    # Genre information intents
    ("what are action movies", "genre_info"),
    ("tell me about comedies", "genre_info"),
    ("explain horror films", "genre_info"),
    ("what makes a movie a thriller", "genre_info"),
    ("what are documentaries", "genre_info"),
    ("what's science fiction", "genre_info"),
    
    # Popular movies intents
    ("what's popular right now", "popular_movies"),
    ("show me trending movies", "popular_movies"),
    ("what movies are hot right now", "popular_movies"),
    ("what's everyone watching", "popular_movies"),
    ("top movies this week", "popular_movies"),
    ("what are the popular films", "popular_movies"),
    
    # Movie production intents
    ("how are movies made", "movie_making"),
    ("explain film production", "movie_making"),
    ("what's the process of making a movie", "movie_making"),
    ("how do they make movies", "movie_making"),
    ("what goes into producing a film", "movie_making"),
    ("tell me about filmmaking", "movie_making"),
    
    # Preference intents
    ("I like action movies", "preference"),
    ("I love comedies", "preference"),
    ("I hate horror films", "preference"),
    ("I enjoy sci-fi", "preference"),
    ("I'm not a fan of rom-coms", "preference"),
    ("romance movies are my favorite", "preference"),
    
    # General movie questions
    ("what is the best movie of all time", "general_movie"),
    ("who is the greatest director", "general_movie"),
    ("what was the first movie ever made", "general_movie"),
    ("how much does it cost to make a movie", "general_movie"),
    ("what's the highest grossing film", "general_movie"),
    ("who won best picture last year", "general_movie"),
]

# Prepare the data for training
X = [example for example, _ in intent_examples]
y = [intent for _, intent in intent_examples]

# Train an intent classifier
vectorizer = TfidfVectorizer(tokenizer=LemNormalize, stop_words='english')
X_vectorized = vectorizer.fit_transform(X)

# Create and train the model
intent_classifier = MultinomialNB()
intent_classifier.fit(X_vectorized, y)

# Named Entity Recognition for movie titles
def extract_movie_title(text):
    """
    Extract potential movie titles from text using patterns and NLP
    """
    # Common patterns for movie mentions
    patterns = [
        r"(?:watch|see|saw|like|love|hate|recommend|about|search for|find|lookup|movie called|film called|movie titled|film titled|movie named|film named)\s+([A-Z][^,.!?]*)",
        r"\"([^\"]+)\"",  # Anything in quotes
        r"\'([^\']+)\'",  # Anything in single quotes
        r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)"  # Title case phrases
    ]
    
    potential_titles = []
    
    # Apply patterns
    for pattern in patterns:
        matches = re.findall(pattern, text)
        potential_titles.extend(matches)
    
    # Filter short titles and common words
    filtered_titles = [title for title in potential_titles if len(title.split()) > 1 or len(title) > 5]
    
    if filtered_titles:
        return filtered_titles[0]  # Return the first potential title
    
    # Fallback: extract noun phrases that might be movie titles
    words = nltk.word_tokenize(text)
    pos_tags = nltk.pos_tag(words)
    
    # Look for proper nouns
    proper_nouns = []
    current_noun = []
    
    for word, tag in pos_tags:
        if tag.startswith('NNP'):
            current_noun.append(word)
        elif current_noun:
            if len(current_noun) > 0:
                proper_nouns.append(' '.join(current_noun))
            current_noun = []
    
    # Add the last proper noun if there is one
    if current_noun:
        proper_nouns.append(' '.join(current_noun))
    
    if proper_nouns:
        # Return the longest proper noun as a potential title
        return max(proper_nouns, key=len)
    
    return None

# Extract genre mentions
def extract_genres(text):
    """
    Extract mentioned genres from text
    """
    mentioned_genres = []
    
    for genre in movie_genres.keys():
        if genre in text.lower():
            mentioned_genres.append(genre)
    
    return mentioned_genres

# Sentiment analysis for preferences
def analyze_sentiment(text):
    """
    Analyze sentiment to determine if user likes or dislikes something
    """
    from nltk.sentiment.vader import SentimentIntensityAnalyzer
    
    sid = SentimentIntensityAnalyzer()
    sentiment_scores = sid.polarity_scores(text)
    
    # Check for explicit like/dislike words
    like_words = ['like', 'love', 'enjoy', 'good', 'great', 'awesome', 'amazing', 'excellent', 'favorite']
    dislike_words = ['hate', 'dislike', 'don\'t like', 'terrible', 'awful', 'bad', 'poor', 'horrible', 'worst']
    
    words = text.lower().split()
    
    for like_word in like_words:
        if like_word in words:
            return 'positive'
    
    for dislike_word in dislike_words:
        if dislike_word in words:
            return 'negative'
    
    # If no explicit words, use VADER sentiment
    if sentiment_scores['compound'] >= 0.05:
        return 'positive'
    elif sentiment_scores['compound'] <= -0.05:
        return 'negative'
    else:
        return 'neutral'

# TMDB API Functions
def get_movie_by_id(movie_id):
    """Get detailed information about a specific movie"""
    url = f"{TMDB_BASE_URL}/movie/{movie_id}"
    params = {
        'api_key': TMDB_API_KEY,
        'language': 'en-US',
        'append_to_response': 'credits,similar'
    }
    
    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"Error fetching movie details: {e}")
        return None

def search_movies(query):
    """Search for movies by title"""
    url = f"{TMDB_BASE_URL}/search/movie"
    params = {
        'api_key': TMDB_API_KEY,
        'language': 'en-US',
        'query': query,
        'page': 1,
        'include_adult': False
    }
    
    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        return response.json().get('results', [])
    except requests.exceptions.RequestException as e:
        print(f"Error searching movies: {e}")
        return []

def get_popular_movies():
    """Get a list of currently popular movies"""
    url = f"{TMDB_BASE_URL}/movie/popular"
    params = {
        'api_key': TMDB_API_KEY,
        'language': 'en-US',
        'page': 1
    }
    
    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        return response.json().get('results', [])
    except requests.exceptions.RequestException as e:
        print(f"Error fetching popular movies: {e}")
        return []

def get_recommendations_by_movie(movie_id):
    """Get movie recommendations based on a movie ID"""
    url = f"{TMDB_BASE_URL}/movie/{movie_id}/recommendations"
    params = {
        'api_key': TMDB_API_KEY,
        'language': 'en-US',
        'page': 1
    }
    
    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        return response.json().get('results', [])
    except requests.exceptions.RequestException as e:
        print(f"Error fetching recommendations: {e}")
        return []

def discover_movies_by_genre(genre_name):
    """Discover movies by genre name"""
    # Find the genre ID by name
    genre_id = None
    for id, name in tmdb_genre_ids.items():
        if name.lower() == genre_name.lower():
            genre_id = id
            break
    
    if not genre_id:
        return []
    
    url = f"{TMDB_BASE_URL}/discover/movie"
    params = {
        'api_key': TMDB_API_KEY,
        'language': 'en-US',
        'sort_by': 'popularity.desc',
        'include_adult': False,
        'include_video': False,
        'page': 1,
        'with_genres': genre_id
    }
    
    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        return response.json().get('results', [])
    except requests.exceptions.RequestException as e:
        print(f"Error discovering movies: {e}")
        return []

def format_movie_info(movie):
    """Format movie information for display"""
    genres = []
    if 'genre_ids' in movie:
        genres = [tmdb_genre_ids[id] for id in movie['genre_ids'] if id in tmdb_genre_ids]
    elif 'genres' in movie:
        genres = [genre['name'].lower() for genre in movie['genres']]
    
    release_year = ""
    if movie.get('release_date'):
        try:
            release_year = f" ({movie['release_date'][:4]})"
        except:
            pass
    
    movie_info = f"{movie['title']}{release_year}"
    if movie.get('vote_average'):
        movie_info += f" - Rating: {movie['vote_average']}/10"
    if genres:
        movie_info += f" - Genres: {', '.join(genres)}"
    if movie.get('overview'):
        movie_info += f"\nOverview: {movie['overview']}"
    
    return movie_info

# Contextual conversation handling
conversation_context = {
    'last_movies_mentioned': [],
    'last_genres_mentioned': [],
    'last_intent': None,
    'current_topic': None,
    'questions_asked': 0
}

# User preferences handling with confidence scores
user_preferences = {
    'favorite_genres': {},  # genre -> confidence score
    'favorite_movies': {},  # movie_id -> confidence score
    'disliked_genres': {},  # genre -> confidence score
    'disliked_movies': {},  # movie_id -> confidence score
    'watch_history': set()  # movie_ids the user has seen
}

def update_user_preferences(user_input):
    """
    Update user preferences based on their input using advanced NLP
    """
    # Analyze sentiment
    sentiment = analyze_sentiment(user_input)
    
    # Extract genres
    mentioned_genres = extract_genres(user_input)
    
    # Extract movie titles
    potential_title = extract_movie_title(user_input)
    
    # Update genre preferences
    for genre in mentioned_genres:
        if sentiment == 'positive':
            user_preferences['favorite_genres'][genre] = user_preferences['favorite_genres'].get(genre, 0) + 1
            # If they previously disliked it but now like it, reduce the dislike score
            if genre in user_preferences['disliked_genres']:
                user_preferences['disliked_genres'][genre] = max(0, user_preferences['disliked_genres'].get(genre, 0) - 1)
        
        elif sentiment == 'negative':
            user_preferences['disliked_genres'][genre] = user_preferences['disliked_genres'].get(genre, 0) + 1
            # If they previously liked it but now dislike it, reduce the like score
            if genre in user_preferences['favorite_genres']:
                user_preferences['favorite_genres'][genre] = max(0, user_preferences['favorite_genres'].get(genre, 0) - 1)
    
    # Update movie preferences if a title was detected
    if potential_title and len(potential_title) > 2:  # Ensure it's not too short
        search_results = search_movies(potential_title)
        if search_results:
            movie = search_results[0]
            movie_id = movie['id']
            
            # Check for "watched" or "seen" to update watch history
            if re.search(r'\b(watched|saw|seen)\b', user_input.lower()):
                user_preferences['watch_history'].add(movie_id)
            
            # Update like/dislike based on sentiment
            if sentiment == 'positive':
                user_preferences['favorite_movies'][movie_id] = user_preferences['favorite_movies'].get(movie_id, 0) + 1
                # Add to conversation context
                conversation_context['last_movies_mentioned'].insert(0, movie)
                if len(conversation_context['last_movies_mentioned']) > 5:
                    conversation_context['last_movies_mentioned'].pop()
                
                # If they previously disliked it but now like it, reduce the dislike score
                if movie_id in user_preferences['disliked_movies']:
                    user_preferences['disliked_movies'][movie_id] = max(0, user_preferences['disliked_movies'].get(movie_id, 0) - 1)
            
            elif sentiment == 'negative':
                user_preferences['disliked_movies'][movie_id] = user_preferences['disliked_movies'].get(movie_id, 0) + 1
                
                # If they previously liked it but now dislike it, reduce the like score
                if movie_id in user_preferences['favorite_movies']:
                    user_preferences['favorite_movies'][movie_id] = max(0, user_preferences['favorite_movies'].get(movie_id, 0) - 1)

def get_personalized_recommendations():
    """Get recommendations based on user preferences with weighted scores"""
    # Start with popular movies as a fallback
    recommendations = get_popular_movies()
    recommendation_scores = {movie['id']: 0.5 for movie in recommendations}  # Base score
    
    # If user has favorite movies, get recommendations based on those
    for movie_id, confidence in user_preferences['favorite_movies'].items():
        if confidence > 0:
            movie_recs = get_recommendations_by_movie(movie_id)
            for movie in movie_recs:
                # Weight by confidence and avoid already seen movies
                if movie['id'] not in user_preferences['watch_history']:
                    current_score = recommendation_scores.get(movie['id'], 0)
                    recommendation_scores[movie['id']] = current_score + (confidence * 0.7)
    
    # If user has favorite genres, boost movies from those genres
    favorite_genres = [genre for genre, confidence in user_preferences['favorite_genres'].items() if confidence > 0]
    for genre in favorite_genres:
        genre_movies = discover_movies_by_genre(genre)
        confidence = user_preferences['favorite_genres'].get(genre, 0)
        
        for movie in genre_movies:
            if movie['id'] not in user_preferences['watch_history']:
                current_score = recommendation_scores.get(movie['id'], 0)
                recommendation_scores[movie['id']] = current_score + (confidence * 0.5)
    
    # Penalize disliked genres
    for movie_id in list(recommendation_scores.keys()):
        for movie in recommendations:
            if movie['id'] == movie_id:
                genre_ids = movie.get('genre_ids', [])
                for genre_id in genre_ids:
                    if genre_id in tmdb_genre_ids:
                        genre_name = tmdb_genre_ids[genre_id]
                        if genre_name in user_preferences['disliked_genres']:
                            confidence = user_preferences['disliked_genres'][genre_name]
                            recommendation_scores[movie_id] -= (confidence * 0.8)
    
    # Penalize disliked movies' recommendations
    for movie_id, confidence in user_preferences['disliked_movies'].items():
        if confidence > 0:
            similar_movies = get_recommendations_by_movie(movie_id)
            for movie in similar_movies:
                if movie['id'] in recommendation_scores:
                    recommendation_scores[movie['id']] -= (confidence * 0.6)
    
    # Convert scores back to movies and sort
    scored_recommendations = []
    for movie in recommendations:
        if movie['id'] in recommendation_scores and recommendation_scores[movie['id']] > 0:
            movie['score'] = recommendation_scores[movie['id']]
            scored_recommendations.append(movie)
    
    # Add genre movies that weren't in the original recommendations
    for genre in favorite_genres:
        genre_movies = discover_movies_by_genre(genre)
        for movie in genre_movies:
            if movie['id'] in recommendation_scores and movie['id'] not in [m['id'] for m in scored_recommendations]:
                if recommendation_scores[movie['id']] > 0:
                    movie['score'] = recommendation_scores[movie['id']]
                    scored_recommendations.append(movie)
    
    # Sort by our calculated score
    scored_recommendations.sort(key=lambda x: x.get('score', 0), reverse=True)
    
    # Return top recommendations, filtered for duplicates
    unique_ids = set()
    unique_recommendations = []
    
    for movie in scored_recommendations:
        if movie['id'] not in unique_ids:
            unique_ids.add(movie['id'])
            unique_recommendations.append(movie)
            if len(unique_recommendations) >= 5:
                break
    
    return unique_recommendations

def predict_intent(user_input):
    """
    Predict the intent of the user input using the trained classifier
    """
    input_vectorized = vectorizer.transform([user_input])
    predicted_intent = intent_classifier.predict(input_vectorized)[0]
    
    # Get confidence scores for each intent
    intent_probabilities = intent_classifier.predict_proba(input_vectorized)[0]
    intent_names = intent_classifier.classes_
    confidence = max(intent_probabilities)
    
    # Additional rule-based checks to refine intent prediction
    
    # Check for movie title in search queries
    if predicted_intent == "movie_search" or extract_movie_title(user_input):
        return "movie_search", extract_movie_title(user_input) or user_input.replace("search for", "").replace("find", "").replace("lookup", "").strip()
    
    # Check for genre in genre-specific requests
    if predicted_intent == "genre_recommendation" or predicted_intent == "genre_info":
        genres = extract_genres(user_input)
        if genres:
            if "recommend" in user_input or "suggest" in user_input:
                return "genre_recommendation", genres[0]
            else:
                return "genre_info", genres[0]
    
    # If confidence is low, fall back to more sophisticated detection
    if confidence < 0.6:
        # Check for recommendation keywords
        if any(word in user_input.lower() for word in ["recommend", "suggest", "watch", "good movie"]):
            genres = extract_genres(user_input)
            if genres:
                return "genre_recommendation", genres[0]
            return "recommendation", None
            
        # Check for genre info keywords
        if any(phrase in user_input.lower() for phrase in ["what is", "what are", "tell me about", "explain"]):
            genres = extract_genres(user_input)
            if genres:
                return "genre_info", genres[0]
    
    # Update conversation context
    conversation_context['last_intent'] = predicted_intent
    
    # Return the predicted intent and any entity
    if predicted_intent == "greeting" or predicted_intent == "recommendation" or predicted_intent == "popular_movies" or predicted_intent == "movie_making" or predicted_intent == "general_movie":
        return predicted_intent, None
    
    # For other intents, fall back to basic detection
    return predicted_intent, None

def get_followup_question():
    """
    Generate a contextual follow-up question based on the conversation history
    """
    # Don't ask too many questions in a row
    if conversation_context['questions_asked'] >= 2:
        conversation_context['questions_asked'] = 0
        return None
    
    # If user has mentioned movies but no preferences
    if conversation_context['last_movies_mentioned'] and not user_preferences['favorite_genres'] and not user_preferences['favorite_movies']:
        movie = conversation_context['last_movies_mentioned'][0]
        conversation_context['questions_asked'] += 1
        return f"Did you enjoy {movie['title']}? I could recommend similar movies."
    
    # If user has mentioned genres but no preferences
    if conversation_context['last_genres_mentioned'] and not user_preferences['favorite_genres']:
        genre = conversation_context['last_genres_mentioned'][0]
        conversation_context['questions_asked'] += 1
        return f"Do you generally enjoy {genre} movies? I can suggest some good ones."
    
    # If user has preferences but hasn't asked for recommendations
    if (user_preferences['favorite_genres'] or user_preferences['favorite_movies']) and conversation_context['last_intent'] != "recommendation":
        conversation_context['questions_asked'] += 1
        return "Would you like me to recommend a movie based on your preferences?"
    
    # General follow-up if nothing specific
    if random.random() < 0.3:  # Only ask sometimes
        conversation_context['questions_asked'] += 1
        questions = [
            "What kinds of movies do you usually enjoy?",
            "Have you seen any good movies lately?",
            "Do you have a favorite movie genre?",
            "Are you looking for something to watch tonight?"
        ]
        return random.choice(questions)
    
    return None

# Enhanced response function with NLP capabilities
def response(user_input):
    """
    Generate a response using NLP techniques and API data
    """
    # Update user preferences
    update_user_preferences(user_input)
    
    # Predict intent
    intent, entity = predict_intent(user_input)
    
    # Update conversation context
    if intent:
        conversation_context['last_intent'] = intent
    
    if intent == "greeting":
        greetings = [
            "Hello there! How can I help with movies today?",
            "Hi! I'm your movie assistant. What kind of films do you enjoy?",
            "Hey movie fan! Looking for something to watch?",
            "Greetings! Ready to talk about movies?"
        ]
        return random.choice(greetings)
    
    elif intent == "genre_info" and entity:
        if entity in movie_genres:
            return f"{entity.capitalize()} movies: {movie_genres[entity]}"
        else:
            return f"I don't have specific information about {entity} movies. Would you like me to search for some examples?"
    
    elif intent == "movie_search" and entity:
        search_results = search_movies(entity)
        if not search_results:
            return f"I couldn't find any movies matching '{entity}'. Please try a different search term."
        
        response_text = f"Here's what I found for '{entity}':\n"
        for i, movie in enumerate(search_results[:3], 1):
            response_text += f"{i}. {format_movie_info(movie)}\n\n"
            
            # Add to conversation context
            if movie not in conversation_context['last_movies_mentioned']:
                conversation_context['last_movies_mentioned'].insert(0, movie)
                if len(conversation_context['last_movies_mentioned']) > 5:
                    conversation_context['last_movies_mentioned'].pop()
        
        # Add a contextual question
        followup = get_followup_question()
        if followup:
            response_text += "\n" + followup
            
        return response_text
    
    elif intent == "recommendation":
        recommendations = get_personalized_recommendations()
        if not recommendations:
            popular = get_popular_movies()
            if popular:
                response_text = "Since I don't know your preferences yet, here are some popular movies:\n"
                for i, movie in enumerate(popular[:3], 1):
                    response_text += f"{i}. {format_movie_info(movie)}\n\n"
                return response_text
            else:
                return "I don't have enough information about your preferences yet. Tell me about movies or genres you like!"
        
        # Check if we have preference data to personalize the message
        if user_preferences['favorite_genres'] or user_preferences['favorite_movies']:
            response_text = "Based on your preferences, here are some movies you might enjoy:\n"
        else:
            response_text = "Here are some movie recommendations you might enjoy:\n"
            
        for i, movie in enumerate(recommendations[:3], 1):
            response_text += f"{i}. {format_movie_info(movie)}\n\n"
            
            # Add to conversation context
            if movie not in conversation_context['last_movies_mentioned']:
                conversation_context['last_movies_mentioned'].insert(0, movie)
                if len(conversation_context['last_movies_mentioned']) > 5:
                    conversation_context['last_movies_mentioned'].pop()
        
        # Add why we recommended these (transparency)
        if user_preferences['favorite_genres']:
            top_genres = sorted(user_preferences['favorite_genres'].items(), key=lambda x: x[1], reverse=True)[:2]
            if top_genres:
                genres_text = " and ".join([genre for genre, _ in top_genres])
                response_text += f"I recommended these because you seem to enjoy {genres_text} movies."
        
        # Add a contextual question
        followup = get_followup_question()
        if followup:
            response_text += "\n" + followup
            
        return response_text
    
    elif intent == "genre_recommendation" and entity:
        recommendations = discover_movies_by_genre(entity)
        if not recommendations:
            return f"I couldn't find any {entity} movies to recommend right now. Would you like recommendations for a different genre?"
        
        response_text = f"Here are some {entity} movies you might enjoy:\n"
        for i, movie in enumerate(recommendations[:3], 1):
            response_text += f"{i}. {format_movie_info(movie)}\n\n"
            
            # Add to conversation context
            if movie not in conversation_context['last_movies_mentioned']:
                conversation_context['last_movies_mentioned'].insert(0, movie)
                if len(conversation_context['last_movies_mentioned']) > 5:
                    conversation_context['last_movies_mentioned'].pop()
        
        # Add a contextual question
        followup = get_followup_question()
        if followup:
            response_text += "\n" + followup
            
        return response_text
    
    elif intent == "popular_movies":
        popular = get_popular_movies()
        if not popular:
            return "I couldn't fetch popular movies at the moment. Please try again later."
        
        response_text = "Here are some currently popular movies:\n"
        for i, movie in enumerate(popular[:3], 1):
            response_text += f"{i}. {format_movie_info(movie)}\n\n"
            
            # Add to conversation context
            if movie not in conversation_context['last_movies_mentioned']:
                conversation_context['last_movies_mentioned'].insert(0, movie)
                if len(conversation_context['last_movies_mentioned']) > 5:
                    conversation_context['last_movies_mentioned'].pop()
        
        # Add a contextual question
        followup = get_followup_question()
        if followup:
            response_text += "\n" + followup
            
        return response_text
    
    elif intent == "movie_making":
        return "Movies are made through several stages: First, a screenwriter writes a script. Then, a producer hires people and gets money for the film. Actors and directors read the scripts to learn what to do. The director guides the actors while a camera operator films them. After filming, an editor combines the scenes, and audio engineers add sound and music."
    
    elif intent == "preference":
        # Extract what the user expressed preference about
        genres = extract_genres(user_input)
        potential_title = extract_movie_title(user_input)
        sentiment = analyze_sentiment(user_input)
        
        if genres and sentiment in ['positive', 'negative']:
            genre_str = ", ".join(genres)
            if sentiment == 'positive':
                return f"I see that you enjoy {genre_str} movies! I'll keep that in mind for future recommendations."
            else:
                return f"I've noted that you're not a fan of {genre_str} movies. I'll avoid recommending these in the future."
        
        elif potential_title and sentiment in ['positive', 'negative']:
            search_results = search_movies(potential_title)
            if search_results:
                movie = search_results[0]
                if sentiment == 'positive':
                    return f"I'm glad you enjoyed '{movie['title']}'! I'll recommend similar movies in the future."
                else:
                    return f"I've noted that you didn't like '{movie['title']}'. I'll avoid recommending similar movies."
            
        return "I've updated your preferences based on what you told me. This will help me give you better recommendations!"
    
    elif intent == "general_movie":
        # For general movie questions, try to use our knowledge base first
        vectorizer = TfidfVectorizer(tokenizer=LemNormalize, stop_words='english')
        try:
            tfidf = vectorizer.fit_transform(sentence_tokens + [user_input])
            vals = cosine_similarity(tfidf[-1], tfidf[:-1])
            idx = vals.argsort()[0][-1]
            flat = vals.flatten()
            flat.sort()
            req_tfidf = flat[-1]
            
            if req_tfidf > 0.1:
                response = sentence_tokens[idx]
                
                # Add a contextual question
                followup = get_followup_question()
                if followup:
                    response += "\n\n" + followup
                
                return response
        except:
            pass
        
        # If we couldn't find a good response in our knowledge base
        return "That's an interesting question about movies! While I don't have a specific answer, I can recommend some great films if you tell me what genres you enjoy."
    
    else:
        # Default fallback response using TF-IDF and cosine similarity
        vectorizer = TfidfVectorizer(tokenizer=LemNormalize, stop_words='english')
        try:
            tfidf = vectorizer.fit_transform(sentence_tokens + [user_input])
            vals = cosine_similarity(tfidf[-1], tfidf[:-1])
            idx = vals.argsort()[0][-1]
            flat = vals.flatten()
            flat.sort()
            req_tfidf = flat[-1]
            
            if req_tfidf > 0.1:
                response = sentence_tokens[idx]
                
                # Add a contextual question
                followup = get_followup_question()
                if followup:
                    response += "\n\n" + followup
                
                return response
        except:
            pass
        
        # If all else fails, give a generic response with a question to keep conversation going
        generic_responses = [
            "I'm not sure I understood that correctly. Could you tell me what kinds of movies you enjoy?",
            "Hmm, let's talk more about movies. Do you have a favorite film?",
            "I'm not sure about that, but I'd be happy to recommend some movies! What genres do you like?",
            "I'm still learning about movies. Tell me about some films you've enjoyed recently."
        ]
        
        return random.choice(generic_responses)

# Conversation history tracking
conversation_history = []

# Main conversation loop with improved flow
def start_chat():
    print('Movie Bot: Hello, I am your movie chatbot with AI capabilities! I can recommend movies based on your preferences, search for specific films, and tell you about different genres. What kind of movies do you enjoy?')
    
    loop = True
    while loop:
        user_response = input('You: ')
        
        # Normalize input 
        user_response_processed = user_response.lower()
        
        # Add to conversation history
        conversation_history.append(("user", user_response))
        
        if user_response_processed == 'bye':
            loop = False
            print('Movie Bot: Goodbye! Enjoy your movie watching!')
        
        elif user_response_processed == 'thank you' or user_response_processed == 'thanks':
            print('Movie Bot: You\'re welcome! I\'m happy to help with your movie needs. Is there anything else you\'d like to know?')
            conversation_history.append(("bot", 'You\'re welcome! I\'m happy to help with your movie needs. Is there anything else you\'d like to know?'))
        
        else:
            bot_response = response(user_response)
            print(f'Movie Bot: {bot_response}')
            conversation_history.append(("bot", bot_response))

# Start the chatbot
if __name__ == "__main__":
    if not TMDB_API_KEY:
        print("Warning: TMDB_API_KEY environment variable not set. Please create a .env file with your API key.")
        print("Example: TMDB_API_KEY=your_api_key_here")
    start_chat()
    