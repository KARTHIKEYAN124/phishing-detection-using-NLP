

from __future__ import annotations

import argparse
import html
import re
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


PHISHING_KAGGLE_DATASET = "subhajournal/phishingemails"
ENRON_KAGGLE_DATASET = "wcukierski/enron-email-dataset"
KAGGLE_DATASET = PHISHING_KAGGLE_DATASET
MODEL_PATH = Path("phishing_detector.joblib")
RANDOM_STATE = 42
DEFAULT_PORT = 5000
PHISHING_THRESHOLD = 0.90

# --- FIX 1: Custom stop words that include "email", "mail" and other
#     dataset-specific words that caused innocent emails to be flagged ---
CUSTOM_STOP_WORDS = list(ENGLISH_STOP_WORDS) + [
    "email", "mail", "message", "subject", "dear", "user",
    "would", "could", "please", "thank", "regards", "sincerely",
    "hello", "hi", "hey", "greetings", "sir", "madam",
]

TEXT_COLUMN_CANDIDATES = (
    "text",
    "email_text",
    "email",
    "body",
    "message",
    "content",
    "subject",
)
LABEL_COLUMN_CANDIDATES = (
    "label",
    "class",
    "category",
    "type",
    "status",
    "phishing",
)
PHISHING_WORDS = {"phishing", "phish", "spam", "malicious", "1", "true", "yes"}
SAFE_WORDS = {"legitimate", "legit", "ham", "safe", "benign", "0", "false", "no"}
URGENCY_WORDS = {
    "urgent",
    "immediately",
    "verify",
    "suspended",
    "locked",
    "password",
    "confirm",
    "security",
    "winner",
    "prize",
    "click",
    "limited",
    "expire",
    "payment",
    "bank",
}

_COEFFICIENT_CACHE = {}
_FEATURE_NAME_CACHE = {}


HTML_TEMPLATE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Phishing Detection System</title>
  <style>
    :root { color-scheme: light; --bg: #f6f7f9; --panel: #ffffff; --ink: #17202a; --muted: #647080; --line: #d9e0e8; --danger: #b42318; --danger-bg: #fff1ef; --safe: #087443; --safe-bg: #ecfdf3; --accent: #155eef; }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: Arial, Helvetica, sans-serif; color: var(--ink); background: var(--bg); }
    header { background: #1f2937; color: white; padding: 22px clamp(16px, 4vw, 44px); border-bottom: 4px solid #2dd4bf; }
    header h1 { margin: 0 0 6px; font-size: clamp(24px, 4vw, 38px); letter-spacing: 0; }
    header p { margin: 0; color: #d7dee8; max-width: 900px; line-height: 1.45; }
    main { width: min(1180px, calc(100% - 28px)); margin: 24px auto 40px; display: grid; grid-template-columns: minmax(0, 1.05fr) minmax(320px, .95fr); gap: 18px; }
    section, form { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 18px; box-shadow: 0 10px 25px rgba(16, 24, 40, 0.06); }
    label { display: block; font-weight: 700; margin-bottom: 8px; }
    textarea { width: 100%; min-height: 330px; resize: vertical; border: 1px solid #b8c2ce; border-radius: 6px; padding: 12px; font: 15px/1.45 Consolas, Monaco, monospace; color: var(--ink); background: #fbfcfe; }
    .actions { margin-top: 12px; display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
    button, .sample-button { border: 0; border-radius: 6px; padding: 10px 14px; font-weight: 700; cursor: pointer; background: var(--accent); color: white; }
    .sample-button { background: #475467; text-decoration: none; display: inline-block; }
    .result { display: grid; gap: 14px; }
    .verdict { border-radius: 8px; padding: 16px; border: 1px solid var(--line); }
    .verdict.phishing { background: var(--danger-bg); border-color: #fecdca; }
    .verdict.legitimate { background: var(--safe-bg); border-color: #abefc6; }
    .verdict h2 { margin: 0 0 6px; font-size: 26px; }
    .score { font-size: 42px; line-height: 1; font-weight: 800; margin: 10px 0; }
    .meter { height: 12px; background: #e4e7ec; border-radius: 999px; overflow: hidden; }
    .meter span { display: block; height: 100%; background: var(--accent); width: var(--width); }
    h3 { margin: 0 0 10px; font-size: 18px; }
    .chips, .signals { display: flex; flex-wrap: wrap; gap: 8px; }
    .chip, .signal { border-radius: 999px; padding: 7px 10px; font-size: 14px; border: 1px solid var(--line); background: #f8fafc; }
    .chip.positive { color: var(--danger); background: var(--danger-bg); border-color: #fecdca; }
    .chip.negative { color: var(--safe); background: var(--safe-bg); border-color: #abefc6; }
    .signal strong { font-size: 16px; }
    .empty { color: var(--muted); line-height: 1.5; }
    .error { background: #fff8e6; border: 1px solid #fedf89; color: #7a2e0e; border-radius: 8px; padding: 12px; margin-bottom: 14px; }
    .warning { background: #fffbea; border: 1px solid #fde68a; color: #92400e; border-radius: 8px; padding: 12px; margin-bottom: 14px; font-size: 14px; }
    footer { width: min(1180px, calc(100% - 28px)); margin: 0 auto 24px; color: var(--muted); font-size: 13px; }
    @media (max-width: 860px) { main { grid-template-columns: 1fr; } textarea { min-height: 260px; } }
  </style>
</head>
<body>
  <header>
    <h1>Phishing Detection System</h1>
    <p>Paste email content to classify it and inspect the phrases, links, and urgency cues that influenced the NLP model.</p>
  </header>
  <main>
    <form method="post">
      {% if error %}<div class="error">{{ error }}</div>{% endif %}
      {% if warning %}<div class="warning">{{ warning }}</div>{% endif %}
      <label for="message">Email content</label>
      <textarea id="message" name="message" placeholder="Paste a suspicious email here...">{{ message }}</textarea>
      <div class="actions">
        <button type="submit">Analyze Email</button>
        <a class="sample-button" href="/?sample=phishing">Phishing Sample</a>
        <a class="sample-button" href="/?sample=safe">Safe Sample</a>
      </div>
    </form>
    <section class="result">
      {% if result %}
        <div class="verdict {{ result.label }}">
          <h2>{{ result.label|title }}</h2>
          <p>{{ result.summary }}</p>
          <div class="score">{{ result.confidence_percent }}%</div>
          <div class="meter" style="--width: {{ result.confidence_percent }}%"><span></span></div>
        </div>
        <div>
          <h3>Content Signals</h3>
          <div class="signals">
            {% for item in result.signals %}
              <span class="signal"><strong>{{ item.value }}</strong> {{ item.name }}</span>
            {% endfor %}
          </div>
        </div>
        <div>
          <h3>Why The Model Chose This</h3>
          {% if result.explanations %}
            <div class="chips">
              {% for item in result.explanations %}
                <span class="chip {{ item.direction }}">{{ item.term }}: {{ item.score }}</span>
              {% endfor %}
            </div>
          {% else %}
            <p class="empty">The model did not expose feature weights for this saved classifier, so only content signals are shown.</p>
          {% endif %}
        </div>
      {% else %}
        <p class="empty">Your analysis will appear here after you submit an email. The explanation highlights model-weighted words and phrases that make the message look risky or safe.</p>
      {% endif %}
    </section>
  </main>
  <footer>This system is a decision-support tool. Review high-risk messages manually before acting on them.</footer>
</body>
</html>
"""

SAMPLES = {
    "phishing": """Subject: Urgent account verification required

Dear user, your bank account has been locked due to suspicious activity. Click the secure link below immediately to verify your password and prevent permanent suspension.

http://verify-security-login.example.com/account
""",
    "safe": """Subject: Meeting schedule update

The quarterly planning meeting is scheduled for Tuesday at 10 AM in conference room B. Please review the attached agenda and bring your notes.
""",
}

# --- FIX 2: Minimum number of meaningful words required before classifying ---
MIN_WORD_COUNT = 5


def clean_email_text(text: object) -> str:
    text = "" if pd.isna(text) else str(text)
    text = html.unescape(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " URL ", text)
    text = re.sub(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", " EMAIL ", text)
    text = re.sub(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", " IPADDRESS ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    # --- FIX 3: Remove the plain word "email" and "mail" before TF-IDF ---
    # These words are so common in the training corpus that they gained
    # artificially high phishing weights, causing innocent sentences
    # containing the word "email" to be flagged as phishing.
    text = re.sub(r"\bemail\b", " ", text)
    text = re.sub(r"\bemail address\b", " ", text)
    text = re.sub(r"\bmail\b", " ", text)
    text = re.sub(r"[^a-z0-9_$!?\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def download_kaggle_dataset(dataset_slug: str = KAGGLE_DATASET) -> Path:
    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError("kagglehub is not installed. Run: pip install kagglehub") from exc

    dataset_dir = Path(kagglehub.dataset_download(dataset_slug))
    csv_files = sorted(dataset_dir.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV file found in downloaded dataset: {dataset_dir}")
    return csv_files[0]


def download_standard_datasets() -> tuple[Path, Path]:
    phishing_csv = download_kaggle_dataset(PHISHING_KAGGLE_DATASET)
    legitimate_csv = download_kaggle_dataset(ENRON_KAGGLE_DATASET)
    return legitimate_csv, phishing_csv


def resolve_csv_path(path: Path) -> Path | None:
    if path.is_file() and path.suffix.lower() == ".csv":
        return path
    if path.is_dir():
        csv_files = sorted(path.rglob("*.csv"))
        if csv_files:
            return csv_files[0]
    return None


def find_first_csv(paths: Iterable[Path]) -> Path | None:
    for path in paths:
        resolved = resolve_csv_path(path)
        if resolved is not None:
            return resolved
    return None


def choose_column(columns: Iterable[str], candidates: tuple[str, ...]) -> str | None:
    normalized = {column.lower().strip(): column for column in columns}
    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]

    for column in columns:
        lowered = column.lower()
        if any(candidate in lowered for candidate in candidates):
            return column
    return None


def infer_text_column(df: pd.DataFrame) -> str:
    text_column = choose_column(df.columns, TEXT_COLUMN_CANDIDATES)
    if text_column is not None:
        return text_column

    object_columns = df.select_dtypes(include=("object", "string")).columns
    if len(object_columns) == 0:
        raise ValueError("Could not infer an email text column from the dataset.")
    return max(object_columns, key=lambda col: df[col].astype(str).str.len().mean())


def infer_columns(df: pd.DataFrame) -> tuple[str, str]:
    text_column = infer_text_column(df)
    label_column = choose_column(df.columns, LABEL_COLUMN_CANDIDATES)

    if label_column is None:
        likely_labels = [
            col
            for col in df.columns
            if col != text_column and 2 <= df[col].nunique(dropna=True) <= 5
        ]
        if not likely_labels:
            raise ValueError("Could not infer a label column from the dataset.")
        label_column = likely_labels[0]

    return text_column, label_column


def normalize_label(value: object) -> int:
    label = "" if pd.isna(value) else str(value).strip().lower()
    if label in PHISHING_WORDS:
        return 1
    if label in SAFE_WORDS:
        return 0
    if "phish" in label or "spam" in label or "malicious" in label:
        return 1
    if "legit" in label or "ham" in label or "safe" in label or "benign" in label:
        return 0
    raise ValueError(f"Unknown label value: {value!r}")


def load_dataset(csv_path: Path) -> tuple[pd.Series, pd.Series, str, str]:
    df = pd.read_csv(csv_path)
    text_column, label_column = infer_columns(df)

    data = df[[text_column, label_column]].dropna()
    data["clean_text"] = data[text_column].map(clean_email_text)
    data["target"] = data[label_column].map(normalize_label)
    data = data[data["clean_text"].str.len() > 0].drop_duplicates()

    if data["target"].nunique() != 2:
        raise ValueError("Dataset must contain both phishing and legitimate emails.")

    return data["clean_text"], data["target"], text_column, label_column


def load_source_dataset(path: Path, target_label: int) -> tuple[pd.Series, pd.Series, str]:
    csv_path = resolve_csv_path(path)
    if csv_path is None:
        raise FileNotFoundError(f"No CSV file found at: {path}")

    df = pd.read_csv(csv_path)
    text_column = infer_text_column(df)
    label_column = choose_column(df.columns, LABEL_COLUMN_CANDIDATES)
    data = df[[text_column]].dropna().copy()

    if label_column is not None and label_column in df.columns:
        labeled = df[[text_column, label_column]].dropna().copy()
        try:
            labeled["target"] = labeled[label_column].map(normalize_label)
            data = labeled[labeled["target"] == target_label][[text_column]].copy()
        except ValueError:
            data = df[[text_column]].dropna().copy()

    data["clean_text"] = data[text_column].map(clean_email_text)
    data["target"] = target_label
    data = data[data["clean_text"].str.len() > 0].drop_duplicates()

    if data.empty:
        label_name = "phishing" if target_label == 1 else "legitimate"
        raise ValueError(f"No usable {label_name} rows found in {csv_path}")

    return data["clean_text"], data["target"], str(csv_path)


def build_model() -> Pipeline:
    classifier = CalibratedClassifierCV(LinearSVC(class_weight="balanced"), cv=3)
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    # --- FIX 4: Raised min_df from 2 to 3 to exclude rare
                    #     tokens that may carry dataset-specific bias ---
                    min_df=3,
                    # --- FIX 5: Lowered max_df from 0.95 to 0.90 to exclude
                    #     tokens that are too common to be discriminative ---
                    max_df=0.90,
                    sublinear_tf=True,
                    # --- FIX 6: Use CUSTOM_STOP_WORDS instead of "english"
                    #     to exclude "email", "mail", and other neutral words
                    #     that were poisoned by the training corpus ---
                    stop_words=CUSTOM_STOP_WORDS,
                ),
            ),
            ("classifier", classifier),
        ]
    )


def fit_and_report(texts: pd.Series, labels: pd.Series, model_path: Path, source_note: str) -> None:
    x_train, x_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=labels,
    )

    model = build_model()
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    print(source_note)
    print(f"Samples: {len(texts)}")
    print(f"Legitimate samples: {int((labels == 0).sum())}")
    print(f"Phishing samples: {int((labels == 1).sum())}")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, target_names=["legitimate", "phishing"]))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions))

    joblib.dump(model, model_path)
    load_model.cache_clear()
    _COEFFICIENT_CACHE.clear()
    _FEATURE_NAME_CACHE.clear()
    print(f"\nSaved model to: {model_path.resolve()}")


def train(csv_path: Path, model_path: Path) -> None:
    texts, labels, text_column, label_column = load_dataset(csv_path)
    source_note = f"Dataset: {csv_path}\nText column: {text_column}\nLabel column: {label_column}"
    fit_and_report(texts, labels, model_path, source_note)


def train_from_sources(legitimate_path: Path, phishing_path: Path, model_path: Path) -> None:
    legitimate_texts, legitimate_labels, legitimate_csv = load_source_dataset(legitimate_path, 0)
    phishing_texts, phishing_labels, phishing_csv = load_source_dataset(phishing_path, 1)
    texts = pd.concat([legitimate_texts, phishing_texts], ignore_index=True)
    labels = pd.concat([legitimate_labels, phishing_labels], ignore_index=True)
    source_note = "Legitimate source: " + legitimate_csv + "\n" + "Phishing source: " + phishing_csv
    fit_and_report(texts, labels, model_path, source_note)


@lru_cache(maxsize=2)
def load_model(model_path: str) -> Pipeline:
    return joblib.load(model_path)


def get_linear_coefficients(classifier: object):
    cache_key = id(classifier)
    if cache_key in _COEFFICIENT_CACHE:
        return _COEFFICIENT_CACHE[cache_key]

    coefficients = None
    if hasattr(classifier, "coef_"):
        coefficients = classifier.coef_[0]
    else:
        calibrated_models = getattr(classifier, "calibrated_classifiers_", None)
        if calibrated_models:
            coefficient_sets = []
            for calibrated in calibrated_models:
                estimator = getattr(calibrated, "estimator", None)
                if estimator is None:
                    estimator = getattr(calibrated, "base_estimator", None)
                if estimator is not None and hasattr(estimator, "coef_"):
                    coefficient_sets.append(estimator.coef_[0])
            if coefficient_sets:
                coefficients = sum(coefficient_sets) / len(coefficient_sets)

    _COEFFICIENT_CACHE[cache_key] = coefficients
    return coefficients


def get_feature_names(tfidf: object):
    cache_key = id(tfidf)
    if cache_key not in _FEATURE_NAME_CACHE:
        _FEATURE_NAME_CACHE[cache_key] = tfidf.get_feature_names_out()
    return _FEATURE_NAME_CACHE[cache_key]


def content_signals(message: str) -> list[dict[str, object]]:
    lowered = message.lower()
    return [
        {"name": "URLs", "value": len(re.findall(r"https?://\S+|www\.\S+", message))},
        {"name": "email addresses", "value": len(re.findall(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", message))},
        {"name": "currency cues", "value": len(re.findall(r"[$]|\b(?:usd|inr|euro|dollar|money|payment)\b", lowered))},
        {"name": "urgent keywords", "value": sum(1 for word in URGENCY_WORDS if word in lowered)},
        {"name": "exclamation marks", "value": message.count("!")},
    ]


def explain_prediction(model: Pipeline, clean_message: str, limit: int = 12) -> list[dict[str, object]]:
    tfidf = model.named_steps.get("tfidf")
    classifier = model.named_steps.get("classifier")
    if tfidf is None or classifier is None:
        return []

    coefficients = get_linear_coefficients(classifier)
    if coefficients is None:
        return []

    matrix = tfidf.transform([clean_message])
    feature_names = get_feature_names(tfidf)
    row = matrix.tocoo()
    scored_terms = []
    for _, column, value in zip(row.row, row.col, row.data):
        contribution = float(value * coefficients[column])
        if contribution != 0:
            scored_terms.append((feature_names[column], contribution))

    scored_terms.sort(key=lambda item: abs(item[1]), reverse=True)
    return [
        {"term": term, "score": round(score, 4), "direction": "positive" if score > 0 else "negative"}
        for term, score in scored_terms[:limit]
    ]


def analyze_message(message: str, model_path: Path) -> dict[str, object]:
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}. Train it first.")

    clean_message = clean_email_text(message)

    # --- FIX 7: Reject inputs that are too short to classify reliably.
    #     Very short inputs (under MIN_WORD_COUNT meaningful words) do not
    #     contain enough context for a fair phishing determination. Without
    #     this guard a single biased word like "email" can push confidence
    #     past 90% on a completely innocent 5-word sentence. ---
    word_count = len(clean_message.split())
    if word_count < MIN_WORD_COUNT:
        return {
            "label": "legitimate",
            "confidence": 1.0,
            "confidence_percent": 100.0,
            "phishing_probability": 0.0,
            "summary": (
                f"Input contains only {word_count} meaningful word(s) after cleaning "
                f"and is too short to classify reliably. Treating as legitimate."
            ),
            "signals": content_signals(message),
            "explanations": [],
            "short_input": True,
        }

    model = load_model(str(model_path.resolve()))
    probabilities = model.predict_proba([clean_message])[0]
    phishing_probability = float(probabilities[1]) if len(probabilities) > 1 else float(probabilities[0])
    prediction = 1 if phishing_probability >= PHISHING_THRESHOLD else 0
    confidence = phishing_probability if prediction == 1 else 1.0 - phishing_probability
    label = "phishing" if prediction == 1 else "legitimate"
    summary = (
        "The message contains strong patterns the model learned from phishing emails."
        if prediction == 1
        else "The message does not pass the phishing-risk threshold and looks closer to legitimate email."
    )

    return {
        "label": label,
        "confidence": confidence,
        "confidence_percent": round(confidence * 100, 1),
        "phishing_probability": phishing_probability,
        "summary": summary,
        "signals": content_signals(message),
        "explanations": explain_prediction(model, clean_message),
        "short_input": False,
    }


def predict_email(message: str, model_path: Path) -> None:
    result = analyze_message(message, model_path)
    print(f"Prediction: {result['label']}")
    print(f"Confidence: {result['confidence']:.2%}")
    print(f"Phishing probability: {result['phishing_probability']:.2%}")
    # --- FIX 8: Warn the user in the terminal if the input was too short ---
    if result.get("short_input"):
        print(f"Warning: {result['summary']}")
    else:
        print("\nTop explanation terms:")
        for item in result["explanations"]:
            print(f"  {item['term']}: {item['score']} ({item['direction']})")


def create_app(model_path: Path):
    try:
        from flask import Flask, render_template_string, request
    except ImportError as exc:
        raise RuntimeError("Flask is not installed. Run: pip install -r requirements.txt") from exc

    app = Flask(__name__)

    @app.route("/", methods=["GET", "POST"])
    def index():
        message = ""
        result = None
        error = None
        # --- FIX 9: Pass a warning to the template when input is too short ---
        warning = None

        sample = request.args.get("sample")
        if sample in SAMPLES:
            message = SAMPLES[sample]

        if request.method == "POST":
            message = request.form.get("message", "").strip()
            if not message:
                error = "Paste email content before analyzing."
            else:
                try:
                    result = analyze_message(message, model_path)
                    if result.get("short_input"):
                        warning = result["summary"]
                except Exception as exc:
                    error = str(exc)

        return render_template_string(
            HTML_TEMPLATE,
            message=message,
            result=result,
            error=error,
            warning=warning,
        )

    return app


def serve(model_path: Path, host: str, port: int, debug: bool) -> None:
    app = create_app(model_path)
    print(f"Starting phishing detection website at http://{host}:{port}")
    app.run(host=host, port=port, debug=debug)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train, explain, and serve an NLP phishing email detector.")
    parser.add_argument("--data", type=Path, help="Path to one labeled phishing emails CSV file.")
    parser.add_argument("--legitimate-data", type=Path, help="Path to Enron or another legitimate email CSV/folder.")
    parser.add_argument("--phishing-data", type=Path, help="Path to phishing email CSV/folder.")
    parser.add_argument("--download-kaggle", action="store_true", help="Download the phishingemails Kaggle dataset using kagglehub.")
    parser.add_argument("--download-standard-datasets", action="store_true", help="Download Enron as legitimate and phishingemails as phishing, then train.")
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="Path where the trained model is saved or loaded.")
    parser.add_argument("--predict", help="Classify one email/message using a saved model.")
    parser.add_argument("--serve", action="store_true", help="Run the live phishing detection website.")
    parser.add_argument("--host", default="127.0.0.1", help="Website host address.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Website port.")
    parser.add_argument("--debug", action="store_true", help="Run Flask in debug mode.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.serve:
        serve(args.model, args.host, args.port, args.debug)
        return

    if args.predict:
        predict_email(args.predict, args.model)
        return

    if args.download_standard_datasets:
        legitimate_path, phishing_path = download_standard_datasets()
        train_from_sources(legitimate_path, phishing_path, args.model)
        return

    if args.legitimate_data or args.phishing_data:
        if not args.legitimate_data or not args.phishing_data:
            raise SystemExit("Use both --legitimate-data and --phishing-data together.")
        train_from_sources(args.legitimate_data, args.phishing_data, args.model)
        return

    csv_path = args.data
    if args.download_kaggle:
        csv_path = download_kaggle_dataset(PHISHING_KAGGLE_DATASET)
    elif csv_path is None:
        csv_path = find_first_csv([Path.cwd(), Path("data")])

    if csv_path is None:
        raise SystemExit(
            "No dataset CSV found. Train with one of these commands:\n"
            "  python main.py --legitimate-data path/to/enron.csv --phishing-data path/to/phishing.csv\n"
            "  python main.py --download-standard-datasets\n"
            "  python main.py --data path/to/labeled_phishingemails.csv"
        )

    train(csv_path, args.model)


if __name__ == "__main__":
    main()