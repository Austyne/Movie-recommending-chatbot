# 🎬 MovieBot

An intelligent chatbot that provides personalized movie recommendations using advanced NLP techniques and the TMDb API.

## 📋 Overview

MovieBot is an AI-powered conversational agent that helps users discover movies based on their preferences. It uses natural language processing to understand user intent, sentiment analysis to gauge user preferences, and machine learning to classify queries. The bot integrates with The Movie Database (TMDb) API to provide up-to-date movie information and recommendations.

## ✨ Features

- **Intelligent Conversations**: Natural dialogue flow with context tracking
- **Intent Recognition**: Classifies user requests using machine learning
- **Sentiment Analysis**: Understands when users like or dislike movies and genres
- **Named Entity Recognition**: Identifies movie titles in user messages
- **Personalized Recommendations**: Builds user preference profiles over time
- **Movie Search**: Find specific movies and get detailed information
- **Genre Exploration**: Learn about different movie genres
- **Current Movie Trends**: Discover currently popular movies

## 🛠️ Technology Stack

- **Python 3.12+**: Core programming language
- **NLTK**: Natural Language Toolkit for text processing
- **scikit-learn**: Machine learning for intent classification
- **TMDb API**: Movie database API for recommendations and information
- **Flask & Flask-CORS**: Web API framework (optional web interface)
- **SpeechRecognition**: Voice input capability (optional)

## 🚀 Getting Started

### Prerequisites

- Python 3.12 or higher
- TMDb API key ([get one here](https://www.themoviedb.org/documentation/api))

### Installation

1. Clone this repository:
   ```bash
   git clone https://github.com/HamzaSadiogluUCLL/AdvancedAISemesterProject.git
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   # On Windows
   venv\Scripts\activate
   # On macOS/Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. Install the required packages:
   ```bash
   pip install flask python-dotenv SpeechRecognition pydub flask-cors
   pip install -r requirements.txt
   ```

4. Create a `.env` file in the project root and add your TMDb API key:
   ```
   TMDB_API_KEY="a252a339a07f3cb22d61303b62b251fc"
   ```

### Running the Bot

Run the console version of the bot:
```bash
python chatbot.py
```

For the web interface (if implemented):
```bash
python app.py

## 💬 Usage Examples

Here are some example interactions with MovieBot:

- "Hi there!"
- "I'm looking for a good sci-fi movie to watch tonight"
- "I really enjoyed The Matrix"
- "Can you recommend some comedy movies?"
- "Tell me about horror films"
- "What are some popular movies right now?"
- "Search for Inception"
- "I hate romantic comedies"


## 🧠 How It Works

MovieBot processes user messages through several steps:

1. **Text Preprocessing**: Tokenization, lemmatization, and normalization
2. **Intent Classification**: Determines what the user wants to do
3. **Entity Extraction**: Identifies movie titles and genres mentioned
4. **Sentiment Analysis**: Determines if the user likes or dislikes something
5. **User Preference Tracking**: Builds a profile of user preferences
6. **API Integration**: Queries TMDb for movie data
7. **Response Generation**: Creates contextually appropriate responses
8. **Dialogue Management**: Maintains conversation history and context

## 📚 API Documentation

The bot uses the following TMDb API endpoints:

- `/search/movie`: Search for movies by title
- `/movie/{movie_id}`: Get detailed information about a movie
- `/movie/popular`: Get currently popular movies
- `/movie/{movie_id}/recommendations`: Get movie recommendations
- `/discover/movie`: Discover movies by genre


## 🙏 Acknowledgements

- [The Movie Database (TMDb)](https://www.themoviedb.org/) for their excellent API
- [NLTK](https://www.nltk.org/) for natural language processing tools
- [scikit-learn](https://scikit-learn.org/) for machine learning capabilities
