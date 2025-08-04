import os
from flask import Flask, request, jsonify
from agentscope.service import bing_search, ServiceExecStatus

app = Flask(__name__)


os.environ['BING_SUBSCRIPTION_KEY'] = '' 
os.environ['BING_ENDPOINT'] = 'https://api.bing.microsoft.com/'

@app.route('/search', methods=['POST'])
def search():
    data = request.json
    query = data.get('query')
    num_results = data.get('num_results', 5)

    if not query:
        return jsonify({"error": "No query provided"}), 400

    try:
        results = bing_search(
            question=query,
            api_key=os.environ['BING_SUBSCRIPTION_KEY'],
            num_results=num_results,
            mkt="en-US", 
            endpoint=os.environ['BING_ENDPOINT']
        )

        if results.status == ServiceExecStatus.SUCCESS:
            return jsonify({"status": "success", "results": results.content})
        else:
            return jsonify({"status": "error", "message": str(results.content)}), 500
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000)