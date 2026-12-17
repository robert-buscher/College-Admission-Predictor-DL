# Big Ten Admissions Predictions

Created by Robert Buscher and Justin Weeda

This project uses a PyTorch FT-Transformer to predict simulated admission outcomes for 18 Big Ten schools. It compares the transformer with Logistic Regression, Gradient Boosting, and an MLP.

The data contains fictional students. These predictions do not represent actual college admission chances.

## Project Files

- modelBuilder.py — Prepares the data, trains the models, and saves results.
- model.py — Defines the MLP and FT-Transformer.
- admission_model.pt — Saved transformer and preprocessing.
- app.py — Runs the optional Flask website.
- data/ — Dataset, definitions, and sources.
- results/ — Model comparisons, ablations, confusion matrices, and predictions.
- templates/ — Website pages.
- static/ — Website CSS.

## Installation

Run these commands in the project folder:

python3 -m venv .venv
source .venv/bin/activate
pip install torch pandas numpy scikit-learn scipy matplotlib Flask

The saved model may require the package versions used during training.

## Training

Run:

python modelBuilder.py

The script samples 20,000 students and splits them into 70% training, 15% validation, and 15% testing. Students are split before creating one row per school.

The transformer uses two layers, four attention heads, and early stopping. Training runs on the CPU. Results are saved in results/, and the model is saved as admission_model.pt.

## Results

| Model | Accuracy | Rejection Recall | ROC-AUC |
|---|---|---|---|
| Logistic Regression | 86.6% | 86.7% | 0.945 |
| Gradient Boosting | 88.2% | 88.3% | 0.956 |
| MLP | 88.2% | 88.6% | 0.956 |
| FT-Transformer | 88.2% | 89.6% | 0.957 |

The transformer had the highest rejection recall, but similar accuracy to Gradient Boosting and the MLP. Removing school identity reduced accuracy to 72.2%.

## Limitations

The dataset is synthetic, and the experiments use one random seed. Performance on this dataset does not establish accuracy on real applicants. The transformer also took longer to train than the other models.

## Running the Website

Run:

python app.py

Open http://127.0.0.1:5000, enter an applicant profile, and click "Get predictions."

Keep the terminal running while using the website. Press Control + C to stop it.

## Sources

Dataset sources and generation details are included in data/READ_ME_FIRST.txt and data/school_benchmarks.csv.