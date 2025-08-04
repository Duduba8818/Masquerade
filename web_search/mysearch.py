from flask import Flask, request, jsonify
import requests

app = Flask(__name__)


API_KEY = ''
SEARCH_ENGINE_ID = '31f7108c3c1ff4168'

def google_search(query, num_results=5):
    url = "https://www.googleapis.com/customsearch/v1"
    
    params = {
        'key': API_KEY,
        'cx': SEARCH_ENGINE_ID,
        'q': query,
        'num': min(num_results, 10)  
    }
    
    try:
        print("Sending request to Google Custom Search API")
        response = requests.get(url, params=params)
        print(f"Response status code: {response.status_code}")
        print(f"Response content: {response.text[:500]}...")  
        response.raise_for_status()
        search_results = response.json()
        
        results = []
        for item in search_results.get('items', []):
            results.append({
                'title': item.get('title'),
                'link': item.get('link'),
                'snippet': item.get('snippet')
            })
        
        return results
    except requests.RequestException as e:
        print(f"An error occurred: {e}")
        if hasattr(e, 'response'):
            print(f"Error response content: {e.response.text}")
        raise Exception(f"An error occurred while searching: {str(e)}")

@app.route('/search', methods=['POST'])
def perform_search():
    data = request.json
    query = data.get('query')
    num_results = data.get('num_results', 5)
    
    print(f"Received query: {query}")
    print(f"Requested number of results: {num_results}")
    
    if not query:
        return jsonify({"error": "No query provided"}), 400
    
    try:
        results = google_search(query, num_results=num_results)
        print("responsecontent",result)
        return jsonify({"results": results})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=True)