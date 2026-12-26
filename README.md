# Intelligent SMS Triage System

### SWYNEX Technologies — Artificial Intelligence Internship
**Task 4: Final AI Application**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E)
![Accuracy](https://img.shields.io/badge/Accuracy-97.49%25-green)
![Tests](https://img.shields.io/badge/Functional_Tests-13%2F14-green)

## Executive Summary

The Intelligent SMS Triage System is an end-to-end
artificial intelligence application that combines
machine learning, natural language processing,
explainable AI and uncertainty-aware decision support.

The application helps users identify potentially unwanted
SMS messages, understand the factors influencing model
predictions and determine when manual review is appropriate.

Developed throughout the four stages of the SWYNEX
Technologies Artificial Intelligence Internship, the
project demonstrates the complete AI development lifecycle,
from problem definition to application implementation
and evaluation.

## Table of Contents

- Problem Definition
- Project Objectives
- Internship Development Journey
- Dataset
- Technology Stack
- Methodology
- System Architecture
- Application Features
- Model Performance
- Functional Evaluation
- Failure Case Analysis
- Application Demonstration
- Installation and Usage
- Responsible AI and Ethics
- Limitations
- Future Improvements
- Author

## Problem Definition

Small businesses and customer-support teams may receive
large volumes of SMS messages containing legitimate
customer communications, unwanted promotions and
potentially deceptive content.

Manually reviewing every message can be inefficient.

This project investigates how machine learning can assist
users in prioritising messages while maintaining human
oversight.

### Target Users

- Small-business owners
- Customer-support administrators
- Shared SMS inbox operators
- Individuals reviewing unwanted messages

## Project Objectives

- Develop an SMS spam classification model.
- Evaluate performance against a statistical baseline.
- Integrate the model into an interactive application.
- Explain individual model predictions.
- Identify uncertain predictions.
- Handle invalid and unrecognised inputs.
- Document performance, limitations and ethical considerations.

## Internship Development Journey

| Task | Development Stage | Deliverable |
|---|---|---|
| Task 1 | AI Problem Design | Problem definition and success criteria |
| Task 2 | Model or API Integration | Streamlit classification prototype |
| Task 3 | Intelligent Feature | Explainability, risk assessment and evaluation |
| Task 4 | Final AI Application | Complete documented AI solution |

## Dataset

The project uses the UCI SMS Spam Collection dataset.

- Original dataset size: 5,574 labelled SMS messages.
- Language: English.
- Classification labels: Ham and Spam.
- Training split: 80%.
- Testing split: 20%.
- Sampling method: Stratified random sampling.

Missing values and duplicate messages were removed
before model training.

Dataset source:

https://archive.ics.uci.edu/dataset/228/sms+spam+collection

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| Pandas | Data preprocessing |
| NumPy | Numerical computation |
| Scikit-learn | Machine-learning modelling |
| TF-IDF | Text feature extraction |
| Logistic Regression | Binary classification |
| Joblib | Model serialisation |
| Streamlit | Interactive user interface |
| GitHub | Version control and documentation |

## Methodology

### 1. Data Preprocessing

- Load labelled SMS messages.
- Remove missing values.
- Remove duplicate messages.
- Separate message text and classification labels.
- Create stratified training and testing datasets.

### 2. Feature Engineering

Term Frequency-Inverse Document Frequency (TF-IDF)
converts SMS messages into numerical feature vectors.

The vectoriser uses:

- Lowercase text transformation.
- English stop-word removal.
- Unigrams and bigrams.

### 3. Model Development

A Logistic Regression classifier is used because it
provides an interpretable and computationally efficient
approach to binary text classification.

Model configuration:

- Class weighting: Balanced.
- Maximum iterations: 1,000.
- Random state: 42.
- Baseline: Majority-class DummyClassifier.

### 4. Model Integration

The TF-IDF vectoriser and Logistic Regression classifier
are combined into a Scikit-learn pipeline.

The trained pipeline is saved using Joblib and loaded
into the Streamlit application for inference.

### 5. Explainable AI

Individual feature contributions are calculated using:

Contribution = TF-IDF Feature Value × Model Coefficient

Positive contributions favour spam classification,
while negative contributions favour ham classification.

These contributions explain the behaviour of the model,
rather than establish whether a message is fraudulent.

## System Architecture

```mermaid
flowchart TD
    A[User SMS Input] --> B[Input Validation]
    B --> C{Valid Input?}
    C -->|No| D[Validation Warning]
    C -->|Yes| E[TF-IDF Vectorisation]
    E --> F{Recognised Features?}
    F -->|No| G[Manual Review]
    F -->|Yes| H[Logistic Regression]
    H --> I[Classification Probabilities]
    I --> J[Risk Assessment]
    I --> K[Explainable AI]
    J --> L[Streamlit Results]
    K --> L
    L --> M[Human Decision]
```

## Application Features

- Interactive SMS classification.
- Predefined demonstration messages.
- Spam and ham probability scores.
- Explainable AI contribution charts.
- Influential word and phrase identification.
- Intelligent risk assessment.
- Manual-review recommendations.
- Empty and whitespace input validation.
- Maximum message length validation.
- Unrecognised feature detection.
- Model-loading and prediction error handling.
- Beginner-friendly user instructions.

No external AI API or secret API keys are required.

## Intelligent Risk Assessment

| Spam Probability | Risk Level | Recommended Action |
|---|---|---|
| Below 40% | Low | Remain cautious |
| 40% to below 80% | Moderate | Manual review |
| 80% or above | High | Prioritise human review |

These thresholds are heuristic prototype rules and
have not been independently validated.

## Model Performance

The trained model was evaluated on 1,034 held-out
SMS messages.

### Baseline Comparison

| Metric | Baseline | Logistic Regression |
|---|---:|---:|
| Accuracy | 87.33% | 97.49% |
| Spam Precision | 0.00 | 0.91 |
| Spam Recall | 0.00 | 0.89 |
| Spam F1-Score | 0.00 | 0.90 |
| Macro Precision | 0.44 | 0.95 |
| Macro Recall | 0.50 | 0.94 |
| Macro F1-Score | 0.47 | 0.94 |
| Weighted F1-Score | 0.81 | 0.97 |

### Classification Report

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Ham | 0.98 | 0.99 | 0.99 | 903 |
| Spam | 0.91 | 0.89 | 0.90 | 131 |
| Macro Average | 0.95 | 0.94 | 0.94 | 1,034 |
| Weighted Average | 0.97 | 0.97 | 0.97 | 1,034 |

### Confusion Matrix

| Actual / Predicted | Ham | Spam |
|---|---:|---:|
| Ham | 892 | 11 |
| Spam | 15 | 116 |

The model correctly classified 1,008 of the
1,034 held-out messages.

### Success Criteria

| Metric | Target | Actual | Status |
|---|---:|---:|---|
| Spam Precision | >=90% | 91.34% | Achieved |
| Spam Recall | >=80% | 88.55% | Achieved |
| Macro F1-Score | >=0.90 | 0.94 | Achieved |
| Outperform Baseline F1 | >0.47 | 0.94 | Achieved |

All four predefined numerical success criteria
were achieved on the reported test split.

## Functional Evaluation

Fourteen manually defined examples were used to evaluate
classification, review recommendations and input handling.

| Evaluation Metric | Result |
|---|---:|
| Total Test Cases | 14 |
| Passed | 13 |
| Review Required | 1 |
| Runtime Errors | 0 |
| Functional Pass Rate | 92.86% |
| Spam Examples Passed | 4/4 |
| Invalid Input Tests Passed | 3/3 |

### Example Inputs and Actual Outputs

| Input | Expected | Actual | Spam Probability |
|---|---|---|---:|
| Hi, are we still meeting tomorrow? | Ham | Ham | 11.13% |
| Congratulations! Claim your free cash prize now! | Spam | Spam | 94.60% |
| Your appointment is confirmed for Monday. | Ham | Ham | 19.32% |
| WIN a FREE holiday! Text WIN now! | Spam | Spam | 97.26% |
| Your order is ready for collection. | Ham | Review | 50.04% |
| Urgent! Claim your reward before midnight! | Spam | Spam | 83.32% |
| Please call me when you get home. | Ham | Ham | 5.47% |
| Free entry! Reply now to win cash! | Spam | Spam | 94.89% |
| Your account has an important notification. | Review | Review | 46.87% |
| Your account is suspended. Verify your details. | Review | Review | 40.74% |
| Empty message | Invalid | Invalid | N/A |
| Whitespace-only message | Invalid | Invalid | N/A |
| xyzabc qwerty zzz | Review | Review | N/A |
| Message exceeding 2,000 characters | Invalid | Invalid | N/A |

Full evaluation results:

[evaluation_results.csv](evaluation_results.csv)

The functional pass rate measures behaviour on these
specific examples. It is not a statistical estimate
of generalisation accuracy.

## Failure Case Analysis

### Legitimate Commercial Message

Input:

"Your order is ready for collection."

Expected outcome: Ham

Actual triage outcome: Manual review

Estimated spam probability: 50.04%

The message triggered the moderate-risk review rule.

This demonstrates that legitimate commercial messages
can produce uncertain predictions and increase the
workload for human reviewers.

The model also produced 11 false positives and
15 false negatives on its held-out test dataset.

Potential improvements include probability calibration,
threshold validation and more representative commercial
SMS training examples.

## Application Demonstration

The application can be launched locally using Streamlit.

Screenshots and demonstration examples are available in:

[Application Screenshots](screenshots/)

## Project Structure

    SWYNEX-Final-AI-Application/
    ├── app.py
    ├── evaluate.py
    ├── evaluation_results.csv
    ├── requirements.txt
    ├── README.md
    ├── .gitignore
    ├── models/
    │   └── sms_classifier.joblib
    ├── src/
    │   └── train.py
    └── screenshots/

## Installation and Usage

### Step 1: Clone the Repository

    git clone https://github.com/neomthembu25-maker/SWYNEX-Final-AI-Application.git

Alternatively, download the repository as a ZIP file
and extract it.

### Step 2: Navigate to the Project

    cd SWYNEX-Final-AI-Application

### Step 3: Install Dependencies

    pip install -r requirements.txt

### Step 4: Launch the Application

    python -m streamlit run app.py

Open the application at:

http://localhost:8504/

### Step 5: Use the Application

1. Select a predefined example or enter an SMS message.
2. Click Analyse Message.
3. Review the classification and probability scores.
4. Examine the influential feature contributions.
5. Follow the human-review recommendation.

### Step 6: Run Functional Evaluation

    python evaluate.py

### Optional: Retrain the Model

Download the SMS Spam Collection dataset from UCI.

Create a data folder and place the SMSSpamCollection
file inside it.

Run:

    python src/train.py

## Responsible AI and Ethics

### Human Oversight

The application provides decision support rather than
autonomous message blocking or deletion.

### Privacy

Users should avoid entering confidential messages,
personal identifiers, financial details or credentials.

The application does not intentionally store user-entered
messages in a persistent database.

### Transparency

Feature contribution charts provide insight into the
factors influencing individual model predictions.

### Fairness

The training dataset is limited to historical English
SMS messages. Performance across different languages,
regions and communication styles has not been established.

### Security

No secret API keys are required.

Only trusted model artefacts should be loaded because
Joblib deserialisation can execute malicious code when
loading untrusted files.

### Accountability

Users remain responsible for their decisions.
A low-risk prediction does not guarantee message safety,
and a high-risk prediction does not prove fraud.

## Limitations

- The model supports English SMS messages only.
- The historical dataset may not represent current
  South African SMS traffic.
- False-positive and false-negative predictions occur.
- Model probabilities have not been independently calibrated.
- Risk thresholds are heuristic.
- Feature contributions do not establish causation.
- Evaluation was conducted on one held-out test split.
- Functional examples are not an independent statistical
  validation dataset.
- Production scalability has not been established.

## Future Improvements

- Batch SMS classification.
- Downloadable classification reports.
- Multilingual SMS classification.
- Probability calibration.
- Risk threshold optimisation.
- More representative South African SMS data.
- Model monitoring and drift detection.
- Public cloud deployment.
- Integration with business messaging platforms.

## Skills Demonstrated

- Statistical modelling
- Natural language processing
- Data preprocessing
- Feature engineering
- Binary classification
- Imbalanced classification
- Model evaluation
- Explainable AI
- Error analysis
- Model integration
- Application development
- Responsible AI
- Technical documentation

## Conclusion

The Intelligent SMS Triage System demonstrates an
end-to-end machine-learning development lifecycle.

The trained model achieved 97.49% accuracy and a
macro F1-score of 0.94 on its held-out test dataset,
substantially outperforming the majority-class baseline.

The final application integrates classification,
explainability, risk assessment and uncertainty handling
into a beginner-friendly interface.

Thirteen of fourteen functional tests passed, with one
legitimate commercial message requiring manual review.

The project demonstrates the practical application
of statistics, machine learning and responsible AI
to a real-world decision-support problem.

## Author

**Neo Mthembu**

BCom Statistics | North-West University

- GitHub: https://github.com/neomthembu25-maker
- Portfolio: https://datascienceportfol.io/neomthembu25

## Acknowledgements

- SWYNEX Technologies
- UCI Machine Learning Repository
- Scikit-learn
- Streamlit
