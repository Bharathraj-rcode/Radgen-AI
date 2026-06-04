from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import base64, os, json, webbrowser, threading, sys

app = Flask(__name__)
CORS(app)

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
FRONTEND  = os.path.join(BASE_DIR, '..', 'frontend')
DATA_DIR  = os.path.join(BASE_DIR, '..', 'data')

# Add backend to path so imports work
sys.path.insert(0, BASE_DIR)

@app.route('/')
def index():
    return send_from_directory(FRONTEND, 'index.html')

@app.route('/frontend/<path:filename>')
def frontend_files(filename):
    return send_from_directory(FRONTEND, filename)

@app.route('/<path:filename>')
def static_files(filename):
    fp = os.path.join(FRONTEND, filename)
    if os.path.exists(fp):
        return send_from_directory(FRONTEND, filename)
    return jsonify({"error": "Not found"}), 404

@app.route('/health')
def health():
    model_ready = os.path.exists(os.path.join(BASE_DIR, '..', 'models', 'chexnet.pth'))
    api_key_set = bool(os.environ.get('ANTHROPIC_API_KEY',''))
    return jsonify({
        "status": "ok",
        "model_loaded": model_ready,
        "api_key_set": api_key_set,
        "mode": "real" if model_ready else "demo"
    })

@app.route('/api/generate-report', methods=['POST'])
def generate_radiology_report():
    if 'image' not in request.files:
        return jsonify({"error": "No image provided"}), 400

    file = request.files['image']
    patient_info = {
        "name":             request.form.get("patient_name", "Anonymous"),
        "age":              request.form.get("patient_age", "Unknown"),
        "sex":              request.form.get("patient_sex", "Unknown"),
        "clinical_history": request.form.get("clinical_history", "Not provided"),
        "modality":         request.form.get("modality", "CXR")
    }

    try:
        from preprocess      import preprocess_image
        from report_generator import generate_report
        from classifier      import classify_pathology
        from fhir_formatter  import to_fhir_report
        from safety_guard    import safety_check

        image_bytes      = file.read()
        image_b64        = base64.b64encode(image_bytes).decode('utf-8')
        preprocessed_b64 = preprocess_image(image_bytes)
        classification   = classify_pathology(image_b64, patient_info)
        safety_result    = safety_check(classification)
        report           = generate_report(image_b64, classification, patient_info, safety_result)
        fhir_output      = to_fhir_report(report, patient_info)

        return jsonify({
            "status":             "success",
            "report":             report,
            "fhir":               fhir_output,
            "classification":     classification,
            "safety":             safety_result,
            "preprocessed_image": preprocessed_b64
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e), "status": "failed"}), 500

@app.route('/api/demo')
def demo_report():
    demo_path = os.path.join(DATA_DIR, 'sample_report_output.json')
    if os.path.exists(demo_path):
        with open(demo_path) as f:
            return jsonify(json.load(f))
    return jsonify({"error": "Demo data not found"}), 404

def open_browser():
    import time
    time.sleep(1.5)
    webbrowser.open('http://localhost:5000')

if __name__ == '__main__':
    print("\n" + "="*50)
    print("  RadGen AI - starting...")
    print("  Open: http://localhost:5000")
    print("  Press Ctrl+C to stop")
    print("="*50 + "\n")
    threading.Thread(target=open_browser, daemon=True).start()
    app.run(debug=False, host='0.0.0.0', port=5000)