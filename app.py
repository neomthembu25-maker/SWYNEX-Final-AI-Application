from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Intelligent SMS Triage",
    page_icon="🛡️",
    layout="wide"
)

MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "sms_classifier.joblib"
)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def explain_prediction(model, message):
    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]

    features = vectorizer.get_feature_names_out()
    transformed = vectorizer.transform([message])

    contributions = (
        transformed.toarray()[0]
        * classifier.coef_[0]
    )

    results = pd.DataFrame({
        "Term": features,
        "Contribution": contributions
    })

    results = results[
        results["Contribution"] != 0
    ].copy()

    results["Influence"] = (
        results["Contribution"].abs()
    )

    return results.sort_values(
        "Influence",
        ascending=False
    ).head(10)


def assess_risk(spam_probability):
    if spam_probability >= 0.80:
        return "High"
    elif spam_probability >= 0.40:
        return "Moderate"
    return "Low"


st.title("🛡️ Intelligent SMS Triage System")

st.caption(
    "SWYNEX Technologies | Task 4: Final AI Application"
)

st.write(
    "An intelligent SMS classification application "
    "that uses machine learning to identify potential "
    "spam, explain predictions and recommend human review."
)

with st.expander("How to use this application"):
    st.markdown("""
    1. Select an example or enter your own SMS message.
    2. Click **Analyse Message**.
    3. Review the classification and probability scores.
    4. Examine the influential words and phrases.
    5. Manually review uncertain or high-risk messages.

    **Privacy:** Avoid entering confidential information.
    """)

st.caption(
    "SWYNEX Technologies | Task 3: Intelligent Feature"
)

try:
    model = load_model()

except Exception:
    st.error(
        "Unable to load the trained model. "
        "Check the models folder and installed dependencies."
    )
    st.stop()


examples = {
    "Custom message": "",
    "Legitimate message":
        "Hi, are we still meeting tomorrow?",
    "Promotional spam":
        "Congratulations! Claim your free cash prize now!",
    "Ambiguous message":
        "You have an important account notification.",
    "Potential phishing":
        "Your account has been suspended. Verify your details now.",
    "Unrecognised text":
        "xyzabc qwerty zzz"
}

selected = st.selectbox(
    "Select an evaluation example",
    list(examples.keys())
)

message = st.text_area(
    "Enter an SMS message",
    value=examples[selected],
    height=150,
    key=selected
)

if st.button("Analyse Message", type="primary"):

    if not message.strip():
        st.warning("Please enter a valid message.")

    elif len(message) > 2000:
        st.warning(
            "Message exceeds the 2,000-character limit."
        )

    else:
        try:
            vectorizer = model.named_steps["tfidf"]
            transformed = vectorizer.transform([message])

            if transformed.nnz == 0:
                st.warning(
                    "No recognised model features were found. "
                    "Unable to provide a reliable classification."
                )
                st.stop()

            prediction = model.predict([message])[0]

            probabilities = model.predict_proba([message])[0]

            scores = dict(
                zip(model.classes_, probabilities)
            )

            spam_probability = scores["spam"]
            confidence = scores[prediction]

            risk = assess_risk(spam_probability)

            st.subheader("Classification Results")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Prediction",
                prediction.upper()
            )

            col2.metric(
                "Model Confidence",
                f"{confidence:.2%}"
            )

            col3.metric(
                "Risk Level",
                risk
            )

            if risk == "High":
                st.error(
                    "High spam risk. Human review recommended."
                )

            elif risk == "Moderate":
                st.warning(
                    "Uncertain or elevated risk. "
                    "Review this message manually."
                )

            else:
                st.success(
                    "Low estimated spam risk. "
                    "This does not guarantee safety."
                )

            st.write("Spam probability")
            st.progress(float(spam_probability))
            st.caption(f"{spam_probability:.2%}")

            st.write("Ham probability")
            st.progress(float(scores["ham"]))
            st.caption(f"{scores['ham']:.2%}")

            st.divider()
            st.subheader("Explainable AI")

            explanation = explain_prediction(
                model,
                message
            )

            if explanation.empty:
                st.info(
                    "No influential terms were identified."
                )

            else:
                st.bar_chart(
                    explanation.set_index("Term")[
                        "Contribution"
                    ]
                )

                st.dataframe(
                    explanation[
                        ["Term", "Contribution"]
                    ],
                    hide_index=True
                )

                st.caption(
                    "Positive contributions favour spam. "
                    "Negative contributions favour ham."
                )

            st.info(
                "Predictions support human review. "
                "Messages are never automatically deleted."
            )

        except Exception:
            st.error(
                "An unexpected prediction error occurred. "
                "Check the input and model configuration."
            )

with st.sidebar:
    st.header("Model Information")

    st.write("**Model:** Logistic Regression")
    st.write("**Features:** TF-IDF")
    st.write("**Dataset:** UCI SMS Spam Collection")
    st.write("**Test accuracy:** 97.49%")
    st.write("**Macro F1-score:** 0.94")

    st.divider()

    st.header("Risk Thresholds")

    st.write("High: 80% or above")
    st.write("Moderate: 40% to below 80%")
    st.write("Low: Below 40%")

    st.caption(
        "Risk thresholds are prototype rules, "
        "not independently validated safety thresholds."
    )

    st.caption("Developed by Neo Mthembu")
