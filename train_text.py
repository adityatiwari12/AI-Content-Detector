import os
import pickle
import pandas as pd
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

def train_text_model(output_path, local_csv_path, num_samples=15000):
    """
    Downloads the ilyasoulk/ai-vs-human dataset from Hugging Face,
    saves it locally as CSV, trains a TF-IDF + Logistic Regression classifier,
    and exports the model pipeline to a pickle file.
    """
    print("=" * 60)
    print("  AI vs Human Text Classifier - Training Pipeline")
    print("=" * 60)

    # ── Step 1: Load dataset from Hugging Face ──────────────────────
    print("\n[1/5] Loading dataset from Hugging Face (ilyasoulk/ai-vs-human)...")
    ds = load_dataset('ilyasoulk/ai-vs-human', split=f'train[:{num_samples}]')
    print(f"      Loaded {len(ds)} sample pairs.")

    # ── Step 2: Prepare texts and labels ────────────────────────────
    print("[2/5] Preparing texts and labels...")
    texts = []
    labels = []

    for item in ds:
        ai_text = item.get('ai', '')
        human_text = item.get('human', '')

        if ai_text and len(ai_text.strip()) > 50:
            texts.append(ai_text.strip())
            labels.append(0)  # 0 = AI Generated

        if human_text and len(human_text.strip()) > 50:
            texts.append(human_text.strip())
            labels.append(1)  # 1 = Human Written

    print(f"      Total samples: {len(texts)}")
    print(f"      AI samples: {labels.count(0)}, Human samples: {labels.count(1)}")

    # ── Step 3: Save dataset locally as CSV ─────────────────────────
    print(f"[3/5] Saving dataset locally to {local_csv_path}...")
    os.makedirs(os.path.dirname(local_csv_path), exist_ok=True)
    df = pd.DataFrame({'text': texts, 'label': labels})
    df.to_csv(local_csv_path, index=False)
    print(f"      Saved {len(df)} rows.")

    # ── Step 4: Train the model ─────────────────────────────────────
    print("[4/5] Training TF-IDF + Logistic Regression model...")
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=10000, stop_words='english', ngram_range=(1, 2))),
        ('clf', LogisticRegression(random_state=42, max_iter=1000, C=1.0))
    ])

    pipeline.fit(X_train, y_train)

    # Evaluate
    preds = pipeline.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"\n      Validation Accuracy: {acc:.4f}")
    print("\n      Classification Report:")
    print(classification_report(y_test, preds, target_names=['AI Generated', 'Human Written']))

    # ── Step 5: Save the model ──────────────────────────────────────
    print(f"[5/5] Saving model to {output_path}...")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'wb') as f:
        pickle.dump(pipeline, f)

    print(f"      Model saved successfully!")
    print("=" * 60)
    return output_path


if __name__ == '__main__':
    output_path = r"models\text_classifier.pkl"
    local_csv_path = r"datasets\texts\ai_vs_human_text.csv"
    train_text_model(output_path, local_csv_path)
