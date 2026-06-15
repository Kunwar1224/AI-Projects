from flask import Flask, render_template, request, jsonify
from recommender import train_or_load

app = Flask(__name__)

recommender = train_or_load()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/recommend', methods=['POST'])
def recommend():
    data = request.get_json()
    title = data.get('title', '')
    
    if not title:
        return jsonify({'error': 'Movie title required'}), 400
    
    recommendations = recommender.get_recommendations(title)
    
    if not recommendations:
        return jsonify({'error': f'Movie "{title}" not found'}), 404
    
    return jsonify({
        'success': True,
        'query': title,
        'recommendations': recommendations
    })

@app.route('/search', methods=['POST'])
def search():
    data = request.get_json()
    query = data.get('query', '')
    
    if not query:
        return jsonify({'error': 'Search query required'}), 400
    
    results = recommender.search_movies(query)
    return jsonify({
        'success': True,
        'query': query,
        'results': results
    })

@app.route('/popular')
def popular():
    movies = recommender.get_popular_movies()
    return jsonify({
        'success': True,
        'movies': movies
    })

@app.route('/movies')
def get_movies():
    movies = recommender.movies_df[['title', 'genres']].head(50).to_dict('records')
    return jsonify({
        'success': True,
        'movies': movies
    })

if __name__ == '__main__':
    app.run(debug=True, port=5003)
