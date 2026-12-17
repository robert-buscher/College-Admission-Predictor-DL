from pathlib import Path
import math
import pandas as pd
import torch
from flask import Flask, request, jsonify, render_template
from model import FTTransformer

app = Flask(__name__)
BASE = Path(__file__).resolve().parent

# LOAD THE SAVED MODEL BUNDLE (made by modelBuilder.py)

bundle = torch.load(BASE / "admission_model.pt", weights_only=False)
model = FTTransformer(**bundle["config"])
model.load_state_dict(bundle["model_state"])
model.eval()                      
encoder = bundle["preprocess"]



benchmarks = pd.read_csv(BASE / "data" / "school_benchmarks.csv").set_index("column_prefix")
SCHOOLS = bundle["schools"]
SCHOOL_NAMES = benchmarks["school"].to_dict()
SCHOOL_STATES = benchmarks["school_state"].to_dict()

FIELDS = {
    'gpa_unweighted': (0, 4, False, True),
    'sat_score': (400, 1600, True, False), 
    'act_score': (1, 36, True, False),     
    'ap_courses': (0, 15, True, True),
    'extracurriculars': (0, 15, True, True),
    'leadership_activities': (0, 8, True, True),
    'volunteer_hours': (0, 1200, True, True),
    'essay_score': (1, 10, False, True),
    'recommendation_score': (1, 10, False, True),
    'interview_score': (1, 10, False, True),
    'annual_household_income_usd': (0, 10_000_000, False, True),
}

onehot = encoder.named_transformers_['cat'].named_steps['onehot']
categories = dict(zip(['school', 'gender', 'state', 'test_submission'], [c.tolist() for c in onehot.categories_]))
CHOICES = {'gender': categories['gender'], 'state': categories['state']}

# EXAMPLE STUDENTS
EXAMPLES = {
    'strong': {'state': 'MI', 'gender': 'Female', 'annual_household_income_usd': 90000, 'gpa_unweighted': 3.95,
               'ap_courses': 8, 'sat_score': 1480, 'act_score': '', 'extracurriculars': 7, 'leadership_activities': 3,
               'volunteer_hours': 150, 'essay_score': 8.5, 'recommendation_score': 8.5, 'interview_score': 8},
    'average': {'state': 'OH', 'gender': 'Male', 'annual_household_income_usd': 75000, 'gpa_unweighted': 3.4,
                'ap_courses': 3, 'sat_score': 1150, 'act_score': '', 'extracurriculars': 4, 'leadership_activities': 1,
                'volunteer_hours': 40, 'essay_score': 6.5, 'recommendation_score': 6.5, 'interview_score': 6.5},
}

def group(p):
    if p >= 0.7:
        return 'Likely'
    if p >= 0.3:
        return 'Toss-up'
    return 'Reach'

def makePrediction(data):
    row = {}
    for name, (low, high, integer, required) in FIELDS.items():
        raw = data.get(name)
        if raw is None or str(raw).strip() == "":
            if required:
                raise ValueError(f"{name} is required.")
            row[name] = float("nan") 
            continue
        try:
            value = float(raw)
        except:
            raise ValueError(f"{name} must be a number.") from None
        if isinstance(raw, bool) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"{name} must be between {low} and {high}.")
        if integer and not value.is_integer():
            raise ValueError(f"{name} must be a whole number.")
        row[name] = value
    for name, choices in CHOICES.items():
        value = data.get(name)
        if value not in choices:
            raise ValueError(f"{name} must be one of {choices}.")
        row[name] = value

    row['sat_submitted'] = int(not math.isnan(row['sat_score']))
    row['act_submitted'] = int(not math.isnan(row['act_score']))
    row['test_submission'] = {(0, 0): "Test optional", (1, 0): "SAT only",
                              (0, 1): "ACT only", (1, 1): "SAT and ACT"}[(row['sat_submitted'], row['act_submitted'])]

    frame = pd.DataFrame([{**row, 'school': s, 'in_state': int(row['state'] == SCHOOL_STATES[s])} for s in SCHOOLS])
    encoded = torch.tensor(encoder.transform(frame[bundle["feature_cols"]]), dtype=torch.float32)
    with torch.no_grad():
        probabilities = torch.sigmoid(model(encoded)).tolist()

    results = [{'school': SCHOOL_NAMES[s],
            'probability': p,
            'prediction': 'Admitted' if p >= 0.5 else 'Not Admitted',
            'group': group(p),
            'in_state': row['state'] == SCHOOL_STATES[s]}
            for s, p in zip(SCHOOLS, probabilities)]
    return sorted(results, key=lambda r: r['probability'], reverse=True)

@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        try:
            results = makePrediction(request.form)
            form = request.form
            summary = [f"GPA {form['gpa_unweighted']}",
                       f"SAT {form['sat_score']}" if form.get('sat_score') else None,
                       f"ACT {form['act_score']}" if form.get('act_score') else None,
                       "Test optional" if not form.get('sat_score') and not form.get('act_score') else None,
                       f"{form['ap_courses']} AP courses",
                       f"Home state {form['state']}"]
            return render_template("result.html", results=results,
                                   summary=" · ".join(x for x in summary if x),
                                   groups=['Likely', 'Toss-up', 'Reach'])
        except ValueError as error:
            return render_template(
                "index.html",
                fields=FIELDS,
                choices=CHOICES,
                values=request.form,
                error=str(error)
            ), 400

    return render_template(
        "index.html",
        fields=FIELDS,
        choices=CHOICES,
        values=EXAMPLES.get(request.args.get('example'), {}) 
    )

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify(error="Send a JSON object with all applicant fields."), 400

    try:
        return jsonify(makePrediction(data))
    except ValueError as error:
        return jsonify(error=str(error)), 400

if __name__ == "__main__":
    app.run()