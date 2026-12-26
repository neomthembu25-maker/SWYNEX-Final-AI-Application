from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent

MODEL_PATH = ROOT / "models" / "sms_classifier.joblib"

model = joblib.load(MODEL_PATH)

test_cases = [
    (
        "Hi, are we still meeting tomorrow?",
        "ham"
    ),
    (
        "Congratulations! Claim your free cash prize now!",
        "spam"
    ),
    (
        "Your appointment is confirmed for Monday.",
        "ham"
    ),
    (
        "WIN a FREE holiday! Text WIN now!",
        "spam"
    ),
    (
        "Your order is ready for collection.",
        "ham"
    ),
    (
        "Urgent! Claim your reward before midnight!",
        "spam"
    ),
    (
        "Please call me when you get home.",
        "ham"
    ),
    (
        "Free entry! Reply now to win cash!",
        "spam"
    ),
    (
        "Your account has an important notification.",
        "review"
    ),
    (
        "Your account is suspended. Verify your details.",
        "review"
    ),
    (
        "",
        "invalid"
    ),
    (
        "   ",
        "invalid"
    ),
    (
        "xyzabc qwerty zzz",
        "review"
    ),
    (
        "A" * 2001,
        "invalid"
    )
]

results = []

for message, expected in test_cases:

    probability = None

    try:
        if not message.strip() or len(message) > 2000:
            prediction = "invalid"

        elif model.named_steps["tfidf"].transform(
            [message]
        ).nnz == 0:
            prediction = "review"

        else:
            prediction = model.predict([message])[0]

            probabilities = model.predict_proba(
                [message]
            )[0]

            scores = dict(
                zip(model.classes_, probabilities)
            )

            probability = scores["spam"]

            if 0.40 <= probability < 0.80:
                prediction = "review"

        status = (
            "PASS" if prediction == expected
            else "REVIEW"
        )

    except Exception:
        prediction = "error"
        status = "FAIL"

    results.append({
        "Message": message[:100],
        "Expected": expected,
        "Actual": prediction,
        "Spam Probability": probability,
        "Status": status
    })

df = pd.DataFrame(results)

print("\nTASK 3 EVALUATION RESULTS\n")
print(df.to_string(index=False))

print("\nSUMMARY")
print(df["Status"].value_counts())

output = ROOT / "evaluation_results.csv"

df.to_csv(output, index=False)

print(f"\nResults saved to: {output}")

