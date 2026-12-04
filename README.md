# SME Loan Default Prediction

Built for the **Capital Youth Expo (CYE) AI Challenge 2026**. This project predicts whether an SME working-capital loan will default using information available at application time.

## Results

The model achieved **0.8350 Macro F1** on a stratified holdout of 1,600 applications. Macro F1 is the challenge’s primary metric and gives equal weight to both classes.

| Metric | Development cross-validation | Holdout |
|---|---:|---:|
| Macro F1 | 0.8289 | **0.8350** |
| ROC AUC | 0.9285 | 0.9332 |
| Default precision | 73.67% | 74.79% |
| Default recall | 68.48% | 69.44% |
| Accuracy | 91.17% | 91.50% |

On the holdout, the model identified **175 of 252 defaults** and incorrectly flagged **59 of 1,348 repaid loans**. The blind-test score is unknown.

## Approach

- **Features:** Debt-to-equity, loan-to-revenue, collateral coverage, cash reserves, and repayment history capture different sources of credit risk.
- **Preprocessing:** Numeric imputation, scaling, and categorical encoding are fitted separately within each training fold. Missing values are tracked where they can carry predictive information.
- **Model:** Two L2-regularized logistic regressions predict default probabilities, which are averaged.
- **Validation:** Three repeats of stratified five-fold cross-validation on 6,400 development rows were used to select a decision threshold of **0.3825**. The threshold was then evaluated on the 1,600-row holdout.
- **Interpretability:** The notebook includes charts for class balance, missing values, default rates, the holdout confusion matrix, and grouped permutation importance.

## Project structure

```text
.
├── README.md
├── solution.ipynb
├── data/
│   ├── sample_submission.csv
│   ├── test.csv
│   └── train.csv
└── sample/
    └── submission.csv
```

## Run locally

1. Open the repository folder in VS Code with the Python and Jupyter extensions installed.
2. Use a **Python 3.12** environment and install the dependencies:

   ```bash
   python -m pip install ipykernel matplotlib==3.10.8 numpy==2.3.5 pandas==2.2.3 scikit-learn==1.8.0 scipy==1.17.0 threadpoolctl==3.6.0
   ```

3. Open [solution.ipynb](solution.ipynb), select that environment as the notebook kernel, and choose **Run All**.

The notebook reruns validation, refits the model on all **8,000 labeled applications**, and writes **2,000 predictions** to [sample/submission.csv](sample/submission.csv). The file follows the competition template’s ID order and contains `id` and `default_risk`, where `0` means repaid and `1` means defaulted.

## AI assistance

OpenAI ChatGPT/Codex assisted with coding, debugging, validation, and visualization. The notebook makes zero programmatic LLM API calls and trains only on the supplied competition data.
