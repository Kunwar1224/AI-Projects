import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle
import os
import re

class MovieRecommender:
    def __init__(self):
        self.movies_df = None
        self.tfidf_matrix = None
        self.cosine_sim = None
        self.indices = None
    
    def load_data(self, filepath):
        self.movies_df = pd.read_csv(filepath)
        self.movies_df['genres'] = self.movies_df['genres'].fillna('')
        self.movies_df['overview'] = self.movies_df['overview'].fillna('')
        self.movies_df['keywords'] = self.movies_df['keywords'].fillna('')
        self.movies_df['cast'] = self.movies_df['cast'].fillna('')
        self.movies_df['director'] = self.movies_df['director'].fillna('')
        
        print(f"Loaded {len(self.movies_df)} movies!")
        return self.movies_df
    
    def preprocess_text(self, text):
        text = str(text).lower()
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    def create_features(self):
        features = []
        for idx, row in self.movies_df.iterrows():
            feature = f"{row['genres']} {row['overview']} {row['keywords']} {row['cast']} {row['director']}"
            features.append(self.preprocess_text(feature))
        
        self.movies_df['combined_features'] = features
        
        tfidf = TfidfVectorizer(max_features=5000, stop_words='english')
        self.tfidf_matrix = tfidf.fit_transform(features)
        
        self.cosine_sim = cosine_similarity(self.tfidf_matrix, self.tfidf_matrix)
        
        self.indices = pd.Series(self.movies_df.index, index=self.movies_df['title'].str.lower())
        
        print(f"Features created! Matrix shape: {self.tfidf_matrix.shape}")
        return self.cosine_sim
    
    def get_recommendations(self, title, num_recommendations=10):
        title_lower = title.lower()
        
        if title_lower not in self.indices:
            return []
        
        idx = self.indices[title_lower]
        
        sim_scores = list(enumerate(self.cosine_sim[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = sim_scores[1:num_recommendations+1]
        
        movie_indices = [i[0] for i in sim_scores]
        scores = [i[1] for i in sim_scores]
        
        recommendations = []
        for i, score in zip(movie_indices, scores):
            movie = self.movies_df.iloc[i]
            recommendations.append({
                'title': movie['title'],
                'genres': movie['genres'],
                'overview': movie['overview'][:200] + '...' if len(str(movie['overview'])) > 200 else movie['overview'],
                'score': round(score * 100, 2),
                'release_date': movie.get('release_date', 'N/A'),
                'vote_average': movie.get('vote_average', 'N/A')
            })
        
        return recommendations
    
    def search_movies(self, query):
        query_lower = query.lower()
        results = self.movies_df[
            self.movies_df['title'].str.lower().str.contains(query_lower, na=False) |
            self.movies_df['genres'].str.lower().str.contains(query_lower, na=False)
        ]
        
        movie_list = []
        for _, movie in results.head(20).iterrows():
            movie_list.append({
                'id': movie['id'],
                'title': movie['title'],
                'genres': movie['genres'],
                'overview': movie['overview'][:150] + '...' if len(str(movie['overview'])) > 150 else movie['overview']
            })
        
        return movie_list
    
    def get_popular_movies(self, num_movies=10):
        popular = self.movies_df.nlargest(num_movies, 'vote_average')
        
        movie_list = []
        for _, movie in popular.iterrows():
            movie_list.append({
                'title': movie['title'],
                'genres': movie['genres'],
                'overview': movie['overview'][:150] + '...' if len(str(movie['overview'])) > 150 else movie['overview'],
                'vote_average': movie.get('vote_average', 'N/A'),
                'release_date': movie.get('release_date', 'N/A')
            })
        
        return movie_list
    
    def save_model(self, filepath='movie_model.pkl'):
        model_data = {
            'movies_df': self.movies_df,
            'cosine_sim': self.cosine_sim,
            'indices': self.indices
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath='movie_model.pkl'):
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        self.movies_df = model_data['movies_df']
        self.cosine_sim = model_data['cosine_sim']
        self.indices = model_data['indices']
        print(f"Model loaded from {filepath}")

def train_or_load():
    model_path = 'movie_model.pkl'
    data_path = 'movies.csv'
    
    recommender = MovieRecommender()
    
    need_train = False
    
    if not os.path.exists(model_path):
        need_train = True
        print("No model found. Training new model...")
    else:
        if os.path.exists(data_path):
            model_time = os.path.getmtime(model_path)
            data_time = os.path.getmtime(data_path)
            if data_time > model_time:
                need_train = True
                print("Data updated. Retraining...")
    
    if need_train:
        recommender.load_data(data_path)
        recommender.create_features()
        recommender.save_model(model_path)
        print("Model trained and saved!")
    else:
        recommender.load_model(model_path)
        print("Model loaded from file!")
    
    return recommender

def main():
    recommender = train_or_load()
    
    print("\n" + "="*50)
    print("MOVIE RECOMMENDATION SYSTEM")
    print("="*50)
    print("1. Get recommendations for a movie")
    print("2. Search movies")
    print("3. Get popular movies")
    print("="*50)
    
    while True:
        choice = input("\nSelect option (1/2/3) or 'quit' to exit: ").strip()
        
        if choice.lower() == 'quit':
            print("Goodbye!")
            break
        
        if choice == '1':
            title = input("Enter movie title: ").strip()
            recs = recommender.get_recommendations(title)
            if recs:
                print(f"\nMovies similar to '{title}':")
                for i, rec in enumerate(recs, 1):
                    print(f"\n{i}. {rec['title']}")
                    print(f"   Genres: {rec['genres']}")
                    print(f"   Score: {rec['score']}%")
            else:
                print("Movie not found!")
        
        elif choice == '2':
            query = input("Enter search query: ").strip()
            results = recommender.search_movies(query)
            if results:
                print(f"\nSearch results for '{query}':")
                for movie in results[:10]:
                    print(f"\n- {movie['title']}")
                    print(f"  Genres: {movie['genres']}")
            else:
                print("No movies found!")
        
        elif choice == '3':
            popular = recommender.get_popular_movies()
            print("\nTop 10 Popular Movies:")
            for i, movie in enumerate(popular, 1):
                print(f"\n{i}. {movie['title']}")
                print(f"   Genres: {movie['genres']}")
                print(f"   Rating: {movie['vote_average']}")
        
        else:
            print("Invalid option!")

if __name__ == "__main__":
    main()
