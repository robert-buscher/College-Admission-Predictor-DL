# IMPORTS
import numpy as np
import pandas as pd
import time
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
import torch
from torch.utils.data import TensorDataset, DataLoader
import copy


# can run from any folder
from pathlib import Path

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

HERE = Path(__file__).resolve().parent 
(HERE / "results").mkdir(exist_ok=True) 

print("scikit-learn", sklearn.__version__)

# LOAD DATA

df = pd.read_csv(HERE / "data" / "big_ten_students.csv")
print("rows:", len(df))
print(df.head())

# FIND EACH SCHOOL

schools = [c[:-len("_accepted")] for c in df.columns if c.endswith("_accepted")]
school_cols = [f"{s}_{suffix}" for s in schools for suffix in ("in_state", "accepted")]
student_cols = [c for c in df.columns if c not in school_cols]
print("schools:", schools)
print("student columns:", student_cols)

# SAMPLE STUDENTS (500k students x 18 schools = 9M rows is too many)

df = df.sample(n=20_000, random_state=0)

# SPLIT BY STUDENT FIRST (70/15/15) so no student is in two sets

train_s, temp_s = train_test_split(df, test_size=0.30, random_state=0)
val_s, test_s   = train_test_split(temp_s, test_size=0.50, random_state=0)

# CHOOSE FEATURES

# RESHAPE DATA TO WIDE -> LONG (one row per student + school)

def to_long(wide):
    parts = []
    for s in schools:
        part = wide[student_cols].copy()
        part["school"]   = s
        part["in_state"] = wide[f"{s}_in_state"].values
        part["accepted"] = wide[f"{s}_accepted"].values
        parts.append(part)
    return pd.concat(parts, ignore_index=True)

train_df, val_df, test_df = to_long(train_s), to_long(val_s), to_long(test_s)
print("rows - train:", len(train_df), " val:", len(val_df), " test:", len(test_df))
print("admit rate - train:", round(train_df["accepted"].mean(), 3),
      " val:", round(val_df["accepted"].mean(), 3), " test:", round(test_df["accepted"].mean(), 3))
print(train_df.groupby("school")["accepted"].mean().sort_values().round(3))

NUMERIC_COLS     = ["gpa_unweighted", "sat_score", "act_score", "sat_submitted", "act_submitted", "ap_courses",
                    "extracurriculars", "leadership_activities", "volunteer_hours", "essay_score",
                    "recommendation_score", "interview_score", "annual_household_income_usd", "in_state"]
CATEGORICAL_COLS = ["school", "gender", "state", "test_submission"]
FEATURE_COLS     = NUMERIC_COLS + CATEGORICAL_COLS
TARGET_COL       = "accepted"

X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_COL]
X_val,   y_val   = val_df[FEATURE_COLS],   val_df[TARGET_COL]
X_test,  y_test  = test_df[FEATURE_COLS],  test_df[TARGET_COL]

def scores(name, y_true, prob, train_time):
    pred = (prob >= 0.5).astype(int)
    return {"Model": name,
            "Accuracy": accuracy_score(y_true, pred),
            "Precision": precision_score(y_true, pred, zero_division=0),
            "Recall": recall_score(y_true, pred),
            "Recall (rejected)": recall_score(y_true, pred, pos_label=0),
            "ROC-AUC": roc_auc_score(y_true, prob),
            "Train time (s)": train_time}

results_table = []

print("train:", len(X_train), " val:", len(X_val), " test:", len(X_test))
print("admit rate - train:", round(y_train.mean(), 3),
      " val:", round(y_val.mean(), 3), " test:", round(y_test.mean(), 3))

preprocess = ColumnTransformer(
    transformers=[
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),     NUMERIC_COLS),
        ("cat", Pipeline([                                            
            ("impute", SimpleImputer(strategy="most_frequent")),      
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),       
        ]),                                               CATEGORICAL_COLS),
    ],
    verbose_feature_names_out=False,  
)

log_model = Pipeline([
    ("preprocess", preprocess), 
    ("logreg", LogisticRegression(max_iter=1000, random_state=0, class_weight="balanced")),
])

# Fit score and time Log Reg

start = time.time()
log_model.fit(X_train, y_train)
log_time = time.time() - start # Logistic Regression time

print("Logistic Regression:")
print(f"Training Time: {log_time:.2f}s")
print("Training Accuracy:", round(log_model.score(X_train, y_train), 3))
print("Test Accuracy:", round(log_model.score(X_test, y_test), 3))

majority = max(y_test.mean(), 1 - y_test.mean())
print("majority-class baseline:", round(majority, 3))

results_table.append(scores("Logistic Regression", y_test, log_model.predict_proba(X_test)[:, 1], log_time))


GB_model = Pipeline([
    ("preprocess", clone(preprocess)), # same encoding as logistic
    ("Gradient Boosting", HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, 
                                                         class_weight="balanced", random_state=0))
    ])

# Fit score and time Gradient Boosting

start = time.time()
GB_model.fit(X_train, y_train)
GB_time = time.time() - start # Gradient Boostin time

print("Gradient Boosting:")
print(f"Training Time: {GB_time:.2f}s")
print("Training Accuracy:", round(GB_model.score(X_train, y_train), 3))
print("Test Accuracy:", round(GB_model.score(X_test, y_test), 3))

results_table.append(scores("Gradient Boosting", y_test, GB_model.predict_proba(X_test)[:, 1], GB_time))

baseline_df = pd.DataFrame(results_table).round(3)
print("\n", baseline_df)

ConfusionMatrixDisplay.from_estimator(log_model, X_test, y_test, display_labels=["Rejected", "Admitted"],
                                       cmap="Blues", colorbar=False)
plt.title("Logistic Regression test set")
plt.savefig(HERE / "results" / "confusion_logreg.png", bbox_inches="tight")
plt.close()


logreg = log_model.named_steps["logreg"]
feature_names = log_model.named_steps["preprocess"].get_feature_names_out()

coef = pd.DataFrame({
    'Feature': feature_names,
    'Coefficient': np.round(logreg.coef_[0], 3),
    'Odds Ratio': np.round(np.exp(logreg.coef_[0]), 3),
}).sort_values('Coefficient')
print(f"Intercept: {logreg.intercept_[0]:.3f}")
print(coef)


pred  = log_model.predict(X_test)
proba = log_model.predict_proba(X_test)[:, 1]

results = X_test.copy()
results["actual"] = y_test
results["predicted"] = pred
results["Probability admitted"] = proba.round(3)

wrong = results[results["actual"] != results["predicted"]]
print(f"{len(wrong)} wrong out of {len(results)}")

wrong_examples = pd.concat([wrong[wrong["actual"] == 0].head(3),
                            wrong[wrong["actual"] == 1].head(2)])

print(wrong_examples)



# DEEP LEARNING SETUP - PYTORCH

torch.manual_seed(0)
DEVICE = "cpu"
print("device:", DEVICE)

dl_preprocess = clone(preprocess).fit(X_train)

def to_tensors(X, y):
    X_arr = dl_preprocess.transform(X)
    if hasattr(X_arr, "toarray"):
        X_arr = X_arr.toarray()
    return TensorDataset(torch.tensor(X_arr, dtype=torch.float32),
                         torch.tensor(y.values, dtype=torch.float32))

train_ds = to_tensors(X_train, y_train)
val_ds   = to_tensors(X_val,   y_val)
test_ds  = to_tensors(X_test,  y_test)

train_dl = DataLoader(train_ds, batch_size=512, shuffle=True)
val_dl   = DataLoader(val_ds,   batch_size=4096)
test_dl  = DataLoader(test_ds,  batch_size=4096)

n_features = train_ds.tensors[0].shape[1]
print("features after encoding:", n_features)

pos_weight = torch.tensor(float((y_train == 0).sum() / (y_train == 1).sum()))
print("pos_weight:", round(pos_weight.item(), 3))

# MODELS (from model.py)

from model import MLP, FTTransformer

n_num     = len(NUMERIC_COLS)
cat_sizes = [len(c) for c in dl_preprocess.named_transformers_["cat"].named_steps["onehot"].categories_]
print("numeric:", n_num, " category sizes:", cat_sizes)

# TRAINING LOOP - pytorch

def predict_proba(model, loader):
    model.eval()
    probs = []
    with torch.no_grad():
        for xb, _ in loader:
            probs.append(torch.sigmoid(model(xb.to(DEVICE))).cpu())
    return torch.cat(probs).numpy()

def train(model, train_dl, val_dl, pos_weight=pos_weight, epochs=30, patience=4, lr=1e-3):
    model = model.to(DEVICE)
    loss_fn   = torch.nn.BCEWithLogitsLoss(pos_weight=None if pos_weight is None else pos_weight.to(DEVICE))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    best_loss, best_state, bad_epochs = float("inf"), None, 0

    for epoch in range(1, epochs + 1):
        # Learn from the training data
        model.train()
        for xb, yb in train_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()

        # Validate data
        model.eval()
        total = 0.0
        with torch.no_grad():
            for xb, yb in val_dl:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                total += loss_fn(model(xb), yb).item() * len(yb)
        val_loss = total / len(val_dl.dataset)
        print(f"  epoch {epoch:2}  val loss {val_loss:.4f}")

        # Keep the best model and stop when it stops improving
        if val_loss < best_loss - 1e-4:
            best_loss, best_state, bad_epochs = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"  early stop at epoch {epoch} (best val loss {best_loss:.4f})")
                break

    model.load_state_dict(best_state)             # go back to the best epoch
    return model

# TRAIN THE DL MODELS

print("MLP:")
torch.manual_seed(0)
start = time.time()
mlp = train(MLP(n_features), train_dl, val_dl)
mlp_time = time.time() - start
print(f"Training Time: {mlp_time:.2f}s")
results_table.append(scores("MLP", y_test, predict_proba(mlp, test_dl), mlp_time))

print("FT-Transformer:")
torch.manual_seed(0)
start = time.time()
ft = train(FTTransformer(n_num, cat_sizes), train_dl, val_dl)
ft_time = time.time() - start
print(f"Training Time: {ft_time:.2f}s")
results_table.append(scores("FT-Transformer", y_test, predict_proba(ft, test_dl), ft_time))

# RESULTS TABLE

results_df = pd.DataFrame(results_table).round(3)
print(results_df)
results_df.to_csv(HERE / "results" / "results_table.csv", index=False)



# ABLATIONS

ablation_table = [scores("FT-Transformer (full)", y_test, predict_proba(ft, test_dl), ft_time)]

# no class weighting
print("FT-Transformer, no class weighting:")
torch.manual_seed(0)
start = time.time()
ft_noweight = train(FTTransformer(n_num, cat_sizes), train_dl, val_dl, pos_weight=None)
ablation_table.append(scores("FT, no class weighting", y_test, predict_proba(ft_noweight, test_dl), time.time() - start))

# no school feature
def hide_school(X):
    return X.assign(school="hidden")

ns_train_dl = DataLoader(to_tensors(hide_school(X_train), y_train), batch_size=512, shuffle=True)
ns_val_dl   = DataLoader(to_tensors(hide_school(X_val),   y_val),   batch_size=4096)
ns_test_dl  = DataLoader(to_tensors(hide_school(X_test),  y_test),  batch_size=4096)

print("FT-Transformer, no school feature:")
torch.manual_seed(0)
start = time.time()
ft_noschool = train(FTTransformer(n_num, cat_sizes), ns_train_dl, ns_val_dl)
ablation_table.append(scores("FT, no school feature", y_test, predict_proba(ft_noschool, ns_test_dl), time.time() - start))

# no attention = the MLP
ablation_table.append(scores("No attention (MLP)", y_test, predict_proba(mlp, test_dl), mlp_time))

ablation_df = pd.DataFrame(ablation_table).round(3)
print(ablation_df)
ablation_df.to_csv(HERE / "results" / "ablation_table.csv", index=False)




# PREDICTIONS TABLE

ft_proba = predict_proba(ft, test_dl)

predictions = test_df[["student_id", "school", "gpa_unweighted", "sat_score", "act_score", "in_state"]].copy()
predictions["actual"]                  = y_test.values
predictions["FT predicted"]            = (ft_proba >= 0.5).astype(int)
predictions["FT probability admitted"] = ft_proba.round(3)
predictions["LogReg predicted"]        = log_model.predict(X_test)
predictions.to_csv(HERE / "results" / "predictions.csv", index=False)
print(predictions.head(10))

# PER-SCHOOL ACCURACY

predictions["FT correct"]     = predictions["actual"] == predictions["FT predicted"]
predictions["LogReg correct"] = predictions["actual"] == predictions["LogReg predicted"]

per_school = predictions.groupby("school").agg(admit_rate=("actual", "mean"),
                                               LogReg_accuracy=("LogReg correct", "mean"),
                                               FT_accuracy=("FT correct", "mean"))
per_school["FT gain"] = per_school["FT_accuracy"] - per_school["LogReg_accuracy"]
per_school = per_school.sort_values("FT gain", ascending=False).round(3)
print(per_school)
per_school.to_csv(HERE / "results" / "per_school_accuracy.csv")

# FT-TRANSFORMER CONFUSION MATRIX

ConfusionMatrixDisplay.from_predictions(y_test, predictions["FT predicted"], display_labels=["Rejected", "Admitted"],
                                        cmap="Blues", colorbar=False)
plt.title("FT-Transformer test set")
plt.savefig(HERE / "results" / "confusion_ft.png", bbox_inches="tight")
plt.close()

# FT-TRANSFORMER ERROR ANALYSIS

ft_wrong = predictions[~predictions["FT correct"]]
print(f"{len(ft_wrong)} wrong out of {len(predictions)}")

# borderline = model was unsure (probability 0.35-0.65); confident = model was sure but wrong
borderline = ft_wrong["FT probability admitted"].between(0.35, 0.65)
print("wrong but borderline:", borderline.sum(), " wrong and confident:", (~borderline).sum())

print("most confident mistakes:")
ft_wrong = ft_wrong.assign(confidence=(ft_wrong["FT probability admitted"] - 0.5).abs())
print(ft_wrong.sort_values("confidence", ascending=False).head(5))



# SAVE THE MODEL BUNDLE for Flask

torch.save({
    "model_state":  ft.state_dict(),
    "preprocess":   dl_preprocess,
    "config":       {"n_num": n_num, "cat_sizes": cat_sizes},
    "feature_cols": FEATURE_COLS,
    "schools":      schools,
}, HERE / "admission_model.pt")
print("saved admission_model.pt")

bundle   = torch.load(HERE / "admission_model.pt", weights_only=False)
reloaded = FTTransformer(**bundle["config"])
reloaded.load_state_dict(bundle["model_state"])
reloaded.eval()

X_check = torch.tensor(bundle["preprocess"].transform(X_test[bundle["feature_cols"]].head(5)), dtype=torch.float32)
with torch.no_grad():
    reloaded_proba = torch.sigmoid(reloaded(X_check)).numpy()
print("same probabilities after reload:", np.allclose(reloaded_proba, ft_proba[:5], atol=1e-5))