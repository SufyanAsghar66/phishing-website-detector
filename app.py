# ============================================================
# Machine Learning-Based Phishing Website Detection
# app.py — Flask Web Application
#
# User pastes a URL → we extract all 30 features automatically
# → model predicts Phishing or Legitimate
# ============================================================

from flask import Flask, render_template, request
from feature_extractor import extract_all_features, FEATURE_DEFS
import pickle

app = Flask(__name__)

# ─────────────────────────────────────────────────────────────
# Load Model + Metrics Bundle at Startup
# ─────────────────────────────────────────────────────────────

model   = None
metrics = None

try:
    with open('model.pkl', 'rb') as f:
        bundle = pickle.load(f)

    if isinstance(bundle, dict) and 'model' in bundle:
        model   = bundle['model']
        metrics = bundle['metrics']
    else:
        model = bundle   # backwards-compatible with old pickle format

    print("[✓] model.pkl loaded successfully.")
except FileNotFoundError:
    print("[!] model.pkl not found — run model_training.py first.")


# ─────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────

@app.route('/', methods=['GET', 'POST'])
def index():
    result       = None
    is_phishing  = None
    url_input    = ''
    feat_details = []    # list of (col_name, label, value)
    fetch_error  = None  # warning if page couldn't be fetched

    if request.method == 'POST':
        url_input = request.form.get('url', '').strip()

        if url_input:
            if model is None:
                result = "Model not loaded. Run model_training.py first."
            else:
                # ── Extract all 30 features from the URL automatically ──
                extracted    = extract_all_features(url_input)
                feat_vector  = extracted['vector']    # [30 ints]
                feat_details = extracted['details']   # [(col, label, val), ...]
                fetch_error  = extracted['error']

                # ── Predict ──
                prediction = model.predict([feat_vector])[0]

                if prediction == -1:
                    result      = "This Website is PHISHING"
                    is_phishing = True
                else:
                    result      = "This Website is LEGITIMATE"
                    is_phishing = False

    return render_template(
        'index.html',
        result       = result,
        is_phishing  = is_phishing,
        url_input    = url_input,
        feat_details = feat_details,
        fetch_error  = fetch_error,
        metrics      = metrics,
    )


@app.route('/metrics')
def metrics_page():
    return render_template('metrics.html', metrics=metrics)


# ─────────────────────────────────────────────────────────────
if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
