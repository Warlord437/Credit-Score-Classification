<p align="center">
  <img src="assets/banner.svg" alt="Credit Score Classification" width="100%">
</p>

<p align="center">
  <a href="https://www.kaggle.com/datasets/parisrohan/credit-score-classification"><img alt="Dataset" src="https://img.shields.io/badge/dataset-Kaggle-20BEFF?logo=kaggle&logoColor=white"></a>
  <img alt="Python" src="https://img.shields.io/badge/python-3.10-3776AB?logo=python&logoColor=white">
  <img alt="Keras" src="https://img.shields.io/badge/Keras-ANN-D00000?logo=keras&logoColor=white">
  <img alt="imbalanced-learn" src="https://img.shields.io/badge/imbalanced--learn-SMOTE-F59E0B">
  <img alt="Test accuracy" src="https://img.shields.io/badge/test%20accuracy-85.5%25-22C55E">
</p>

<p align="center">
  <b>Understanding customer credit behaviour, and what a heavily skewed dataset does to a model.</b><br>
  ASU Thunderbird team project: messy real-world-style banking data, cleaned customer by customer, then classified with a neural network.
</p>

---

## The question

Lenders sort people into credit bands from a handful of numbers: income, debt, missed payments, how long they have had credit. This project asks two things:

1. Can a neural network learn those bands from 100,000 monthly customer records?
2. What happens when the bands are badly unbalanced, as they are in real lending data?

## The data

The Kaggle [Credit Score Classification](https://www.kaggle.com/datasets/parisrohan/credit-score-classification) dataset (by Rohan Paris): 150,000 monthly records, one row per customer per month (100,000 labelled for training, 50,000 unlabelled), with 28 columns such as annual income, number of loans, days past due, outstanding debt, credit utilisation and payment behaviour.

<p align="center">
  <img src="assets/class-balance.svg" alt="Standard 53,174, Poor 28,998, Good 17,828" width="70%">
</p>

The data is deliberately dirty: numbers with stray characters stuck to them, placeholder strings like `_______`, `!@9#%8` and `#F%$D@*&8`, credit history written as text (`22 Years and 1 Months`), and about 25% of records with gaps. The labels are skewed too: more than half the customers are **Standard**, and only 18% are **Good**.

## How it works

```mermaid
flowchart LR
    A[150k raw records] --> B[Clean values<br/>strip junk characters]
    B --> C[Fill gaps<br/>per customer]
    C --> D[Encode categories<br/>leave-one-out]
    D --> E[Drop correlated feature<br/>VIF over 5]
    E --> F[SMOTE<br/>balance classes]
    F --> G[Standardise]
    G --> H[Keras ANN<br/>128-128-64-64-3]
    H --> I[Good / Standard / Poor]
```

**1. Cleaning.** The junk placeholders are read as missing, and regular expressions pull the real number out of fields that have stray characters attached. Month names become numbers, and "22 Years and 1 Months" becomes 265 months.

**2. Filling gaps the smart way.** Each customer appears once a month, so gaps are filled from that same customer's other months rather than from the whole dataset:
- name, SSN, occupation, credit mix and monthly salary take the customer's most common value
- credit history age, delayed payments, credit limit changes and credit inquiries are interpolated between the customer's neighbouring months
- payment behaviour is filled from customers with a similar credit utilisation band
- money invested monthly is filled using monthly salary, its strongest correlate
- loan type, which changes over time, is set to `NA` rather than guessed

<p align="center">
  <img src="assets/correlation-matrix.png" alt="Correlation matrix of the numeric features" width="60%">
</p>

**3. Encoding and feature selection.** Categorical columns get leave-one-out target encoding. A variance inflation factor (VIF) check flags `Monthly_Inhand_Salary` (VIF 6.2), which the other columns already explain, so it is dropped. That leaves 25 input features.

**4. Fixing the imbalance.** SMOTE creates synthetic examples of the smaller classes until all three have 53,174 rows each, so the network can't score well by always saying "Standard".

**5. The network.** A feed-forward net: Dense 128 → 128 → 64 → 64, each with ReLU and 20% dropout, then a 3-way softmax. Adam (lr 0.001), batch size 512, up to 500 epochs, early stopping on validation accuracy with patience 20. It stopped at epoch 235.

<p align="center">
  <img src="assets/training-curves.png" alt="Train and validation loss and accuracy over 235 epochs" width="85%">
</p>

## Results

On a 20% hold-out of the balanced data (31,905 rows):

| Metric | Score |
|---|---|
| Accuracy | **85.5%** |
| Loss (categorical cross-entropy) | 0.378 |

<p align="center">
  <img src="assets/confusion-matrix.svg" alt="Confusion matrix: Good 94.4%, Poor 92.0%, Standard 70.1% correct" width="55%">
</p>

The model is strongest at spotting **Good** (94%) and **Poor** (92%) customers. **Standard** is the hard middle band: 30% of Standard customers get pushed into Poor or Good, which makes sense since they sit between the two.

`predicted_results.csv` holds 10,000 encoded records with both the actual and the predicted score. On that file the predictions match the label 72.9% of the time, which is a more sober number than the 85.5% above (see below).

## What we learned about biased data

- **Accuracy alone lies on skewed data.** Without balancing, a model can reach 53% by always answering "Standard". The confusion matrix, not the headline number, shows whether the minority bands are being learned.
- **SMOTE helps the minority bands, but where you apply it matters.** Here SMOTE runs before the train and test split, so synthetic rows built from the same neighbours end up on both sides. That flatters the 85.5%. Splitting first and oversampling only the training part gives an honest test score.
- **Identity columns should not be features.** `ID`, `Customer_ID`, `Name` and `SSN` stay in the feature set after encoding. They carry no real signal about credit behaviour and can let the model memorise customers.
- **A wider study is needed.** The dataset is synthetic-style and one-region. Real credit behaviour varies far more.

## Repository

| File | What it is |
|---|---|
| [`credit-score-classification-with-ann.ipynb`](credit-score-classification-with-ann.ipynb) | Full pipeline: cleaning, imputation, encoding, SMOTE, ANN, evaluation |
| [`Final Project Report.pdf`](Final%20Project%20Report.pdf) | Team paper, *Enhancing Credit Scoring Models with Bidirectional Dense Transformer and XGBoost* |
| [`Final Project Presentation.pdf`](Final%20Project%20Presentation.pdf) | Slide deck for the project |
| [`predicted_results.csv`](predicted_results.csv) | 10,000 encoded records with actual and predicted credit score (0 Good, 1 Poor, 2 Standard) |

The last cell of the notebook starts an XGBoost plus dense network ensemble described in the report. That cell stops with a shape error (a pooling layer expects sequence input), so it isn't part of the results above.

## Run it yourself

The notebook reads from Kaggle paths (`/kaggle/input/credit-score-classification/`), so the fastest route is Kaggle:

1. Create a Kaggle notebook and add the [Credit Score Classification](https://www.kaggle.com/datasets/parisrohan/credit-score-classification) dataset.
2. Upload `credit-score-classification-with-ann.ipynb` and run all cells. A CPU is enough.

Locally, install the libraries below, download the dataset, and change the two `pd.read_csv` paths:

```bash
pip install -r requirements.txt
jupyter notebook credit-score-classification-with-ann.ipynb
```

## Roadmap

- [ ] Split before SMOTE and report per-class precision, recall and F1
- [ ] Drop identity columns from the features
- [ ] Group the split by customer so no person is in both train and test
- [ ] Finish the XGBoost ensemble and compare it against the ANN

## Team

Andre Herndon, Ayush Choudhary, Priyanshi Verma, Thor Abbasi and Tathagata Saha, Arizona State University.

Maintained by Tathagata Saha. [Website](https://personal-website-omega-nine-33.vercel.app) · [GitHub](https://github.com/Warlord437)
