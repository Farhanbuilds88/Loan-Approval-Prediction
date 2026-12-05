# Loan Approval Prediction System

A machine-learning web application that predicts whether a loan
application is likely to be **Approved** or **Rejected** based on
applicant information.

**Live application:** https://fast-loan-approval.streamlit.app/

## Project Overview

This academic project demonstrates an end-to-end supervised
machine-learning workflow: dataset inspection, preprocessing, model
training, model evaluation, saving a trained model pipeline, building a
Streamlit interface, and deploying the app online.

The application uses a trained Random Forest model to predict the likely
loan outcome. Predictions are estimates based on patterns in the
training data, not actual bank decisions or financial advice.

## Dataset

The dataset contains **4,269 records and 13 columns**.

  -----------------------------------------------------------------------
  Column                              Description
  ----------------------------------- -----------------------------------
  `loan_id`                           Unique application identifier; not
                                      a meaningful applicant feature.

  `no_of_dependents`                  Number of people financially
                                      dependent on the applicant.

  `education`                         Graduate or Not Graduate.

  `self_employed`                     Whether the applicant is
                                      self-employed (Yes / No).

  `income_annum`                      Applicant's annual income.

  `loan_amount`                       Amount of loan requested.

  `loan_term`                         Loan repayment period.

  `cibil_score`                       Applicant's CIBIL credit score.

  `residential_assets_value`          Value of residential assets.

  `commercial_assets_value`           Value of commercial assets.

  `luxury_assets_value`               Value of luxury assets.

  `bank_asset_value`                  Value of bank assets.

  `loan_status`                       Target variable: Approved or
                                      Rejected.
  -----------------------------------------------------------------------

### Target variable

`loan_status` is the target: - Approved → `1` - Rejected → `0`

The applicant details are the model inputs. `loan_id` is an identifier
and is not requested in the prediction form.

## Machine-Learning Workflow

1.  Loaded and inspected the dataset.
2.  Confirmed its dimensions: 4,269 rows and 13 columns.
3.  Reviewed column names and data types.
4.  Checked missing values; none were found in the inspected dataset.
5.  Prepared the target labels: Approved as `1`, Rejected as `0`.
6.  Prepared preprocessing for numeric and categorical columns.
7.  Trained Logistic Regression and Random Forest classifiers.
8.  Compared model performance using accuracy, precision, recall, and
    F1-score.
9.  Selected Random Forest based on the recorded evaluation results.
10. Saved the fitted preprocessing-and-model pipeline as
    `loan_model.pkl`.
11. Built the Streamlit application and deployed it using Streamlit
    Community Cloud.

## Models and Evaluation

### Logistic Regression

A supervised classification algorithm used to predict one of two
classes. It estimates class probabilities from a weighted combination of
input features.

### Random Forest Classifier

An ensemble algorithm that combines predictions from multiple decision
trees. It can learn patterns and interactions among applicant features.

### Recorded model results

  Model                     Accuracy    Precision       Recall     F1-score
  --------------------- ------------ ------------ ------------ ------------
  Logistic Regression         85.25%       86.89%       91.50%       89.14%
  Random Forest           **90.05%**   **90.96%**   **94.34%**   **92.62%**

Random Forest achieved higher recorded values across all four metrics
and was selected as the final model.

-   **Accuracy:** Proportion of all predictions that were correct.
-   **Precision:** Of applications predicted as approved, the proportion
    that were actually approved.
-   **Recall:** Of actually approved applications, the proportion
    correctly identified as approved.
-   **F1-score:** Harmonic mean of precision and recall.

These are the recorded project results. Refer to the original training
notebook for the exact train/test split, random seed, and model
hyperparameters.

## Streamlit Application

The web application provides: - Project overview and model
information. - A comparison of the recorded Logistic Regression and
Random Forest metrics. - A form for entering applicant information. - A
prediction using the saved Random Forest pipeline. - The predicted
outcome and probability/confidence information.

The form accepts: - Number of dependents - Education status -
Self-employment status - Annual income - Requested loan amount - Loan
term - CIBIL score - Residential asset value - Commercial asset value -
Luxury asset value - Bank asset value

### How prediction works

1.  The user enters applicant information.
2.  The app arranges the values in the expected feature format.
3.  The saved pipeline applies its fitted preprocessing.
4.  Random Forest predicts Approved (`1`) or Rejected (`0`).
5.  The app displays the result and associated probability/confidence
    information.

The dashboard's model comparison displays previously recorded evaluation
results. The deployed app uses the saved Random Forest pipeline for
predictions; it does not retrain both models whenever a visitor opens
the website.

## Technology Stack

-   Python
-   Pandas
-   NumPy
-   Scikit-learn
-   Joblib / Pickle
-   Streamlit
-   Google Colab
-   GitHub
-   Streamlit Community Cloud

## Repository Structure

``` text
Loan-Approval-Prediction/
├── app.py
├── loan_model.pkl
├── requirements.txt
└── README.md
```

-   `app.py` --- Streamlit interface, model loading, and prediction
    logic.
-   `loan_model.pkl` --- saved fitted preprocessing pipeline and Random
    Forest model.
-   `requirements.txt` --- Python dependencies.
-   `README.md` --- project documentation.

## Run Locally

### Prerequisites

-   Python 3.11 recommended.
-   Git (optional, for cloning).

### 1. Clone the repository

``` bash
git clone https://github.com/Farhanbuilds88/loan-approval-prediction.git
cd loan-approval-prediction
```

Or download and extract the repository ZIP.

### 2. (Optional) Create a virtual environment

Windows:

``` bash
python -m venv venv
venv\Scripts\activate
```

macOS / Linux:

``` bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

``` bash
python -m pip install -r requirements.txt
```

The `requirements.txt` dependencies are:

``` text
streamlit
pandas
numpy
scikit-learn==1.6.1
joblib
```

**Compatibility note:** The saved model was created with Scikit-learn
1.6.1. Keep this version when loading `loan_model.pkl` to reduce pickle
compatibility issues.

### 4. Run the application

``` bash
streamlit run app.py
```

Open the local URL printed in the terminal, usually
`http://localhost:8501`.

## Deployment

The application is deployed using Streamlit Community Cloud.

  Setting              Value
  -------------------- -------------------------------------------
  GitHub repository    `Farhanbuilds88/loan-approval-prediction`
  Branch               `main`
  Main file            `app.py`
  Python environment   Python 3.11
  Scikit-learn         `1.6.1`
  Live app             https://fast-loan-approval.streamlit.app/

## Limitations and Responsible Use

-   The model learns from the supplied dataset and may not generalize to
    every bank, country, or lending policy.
-   Historical data may contain bias or patterns that are not suitable
    for real lending decisions.
-   A prediction is not a guarantee of approval or rejection.
-   Displayed probability/confidence is not certainty.
-   Real lending decisions require broader financial, regulatory, and
    human review.

This project is intended for educational and demonstration purposes, not
real credit decisions.

## Future Improvements

-   Add a confusion matrix and detailed classification report.
-   Perform cross-validation and systematic hyperparameter tuning.
-   Evaluate fairness and performance across relevant applicant groups.
-   Improve input validation and explanations of model outputs.
-   Add monitoring and a governed model-retraining process.

## Author

**Farhan Ali**

GitHub: [Farhanbuilds88](https://github.com/Farhanbuilds88)

------------------------------------------------------------------------

If you find this project useful, explore the repository and try the live
application.
