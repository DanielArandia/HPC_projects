from flask import Flask, request, jsonify
import math

app = Flask(__name__)

def euclidean(a, b):
    """Distancia euclidiana entre dos puntos (x,y)"""
    return math.hypot(a[0] - b[0], a[1] - b[1])

@app.route('/calculate_distance', methods=['POST'])
def calculate_distance():
    # DEBUG: mostrar headers y body crudo para entender por qué falla el parseo
    try:
        raw = request.get_data(as_text=True)
    except Exception:
        raw = "<unable to read raw body>"
    print("--- REQUEST RECEIVED ---")
    print("HEADERS:", dict(request.headers))
    print("RAW BODY:", raw)
    print("------------------------")

    # Intentar parsear JSON con manejo de errores
    try:
        data = request.get_json(force=True)
    except Exception as e:
        print("JSON parse error:", repr(e))
        return jsonify({"error": "invalid_json", "message": str(e), "raw_body": raw}), 400

    path = data.get("path", [])
    if not path or len(path) < 2:
        return jsonify({"total_distance": 0.0})

    total = 0.0
    for i in range(len(path) - 1):
        a = (path[i]["x"], path[i]["y"])
        b = (path[i+1]["x"], path[i+1]["y"])
        total += euclidean(a, b)

    return jsonify({"total_distance": total})
if __name__ == '__main__':
    app.run(host="0.0.0.0", port=5000)
