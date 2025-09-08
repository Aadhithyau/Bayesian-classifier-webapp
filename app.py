from flask import Flask, render_template, request, redirect, url_for, flash
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder
from sklearn.naive_bayes import CategoricalNB

app = Flask(__name__)
app.secret_key = "dev-secret"  # ok for local demos

# ------- In-memory storage (simple & fast) -------
DATA_DF = None  # pandas DataFrame
MODEL = None    # dict holding encoder, classifier, features, target, categories


@app.route("/", methods=["GET"])
def home():
    # If a dataset is already loaded, show target selection immediately
    cols = list(DATA_DF.columns) if isinstance(globals().get("DATA_DF"), pd.DataFrame) else None
    return render_template("upload.html", columns=cols)


@app.route("/upload", methods=["POST"])
def upload():
    global DATA_DF
    file = request.files.get("csv_file")
    if not file or file.filename.strip() == "":
        flash("Please choose a CSV file.", "warning")
        return redirect(url_for("home"))

    try:
        # Read CSV; let pandas infer delimiter
        df = pd.read_csv(file)
    except Exception as e:
        flash(f"Could not read CSV: {e}", "danger")
        return redirect(url_for("home"))

    if df.empty:
        flash("Uploaded CSV is empty.", "warning")
        return redirect(url_for("home"))

    DATA_DF = df
    flash("CSV uploaded. Now choose your target column and train.", "success")
    return redirect(url_for("home"))


@app.route("/train", methods=["POST"])
def train():
    global DATA_DF, MODEL
    if DATA_DF is None:
        flash("Upload a dataset first.", "warning")
        return redirect(url_for("home"))

    # Hard-code the target column
    target = "buys_computer"

    # ✅ Use DATA_DF for the early check (df not defined yet)
    if target not in DATA_DF.columns:
        flash("Dataset must have a 'buys_computer' column.", "danger")
        return redirect(url_for("home"))

    # Now define df
    df = DATA_DF.copy()

    # Cast everything to string and fill NAs, so all features are categorical-friendly
    for col in df.columns:
        df[col] = df[col].astype(str).fillna("NA")

    X = df.drop(columns=[target])
    y = df[target]

    if X.shape[1] == 0:
        flash("Your dataset has no feature columns besides the target.", "danger")
        return redirect(url_for("home"))

    # Fit encoder + model
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    X_enc = enc.fit_transform(X)

    clf = CategoricalNB(alpha=1.0)
    clf.fit(X_enc, y)

    # Recreate categories per feature (for the predict form)
    categories = {col_name: list(cats) for col_name, cats in zip(X.columns.tolist(), enc.categories_)}

    MODEL = {
        "enc": enc,
        "clf": clf,
        "features": X.columns.tolist(),
        "target": target,
        "categories": categories,
        "classes_": list(clf.classes_),
    }

    class_counts = y.value_counts().to_dict()
    return render_template(
        "train.html",
        target=target,
        features=MODEL["features"],
        classes=MODEL["classes_"],
        class_counts=class_counts
    )



@app.route("/predict", methods=["GET", "POST"])
def predict():
    global MODEL
    if MODEL is None:
        flash("Train a model first.", "warning")
        return redirect(url_for("home"))

    features = MODEL["features"]
    categories = MODEL["categories"]

    if request.method == "POST":
        # Collect form selections in feature order
        row = []
        for f in features:
            val = request.form.get(f)
            if val is None:
                flash(f"Please select a value for '{f}'.", "warning")
                return redirect(url_for("predict"))
            row.append(val)

        # Transform and predict
        df_row = pd.DataFrame([row], columns=features)
        # Ensure str dtype to align with fit
        for c in df_row.columns:
            df_row[c] = df_row[c].astype(str)

        x_enc = MODEL["enc"].transform(df_row)
        pred = MODEL["clf"].predict(x_enc)[0]
        probs = MODEL["clf"].predict_proba(x_enc)[0]
        proba_map = dict(zip(MODEL["classes_"], probs))

        return render_template(
            "predict.html",
            features=features,
            categories=categories,
            selection={f: v for f, v in zip(features, row)},
            pred=pred,
            proba=proba_map
        )

    # GET: show empty form
    return render_template("predict.html", features=features, categories=categories, selection=None, pred=None, proba=None)


@app.route("/reset", methods=["POST"])
def reset():
    global DATA_DF, MODEL
    DATA_DF = None
    MODEL = None
    flash("Cleared dataset and model.", "info")
    return redirect(url_for("home"))


if __name__ == "__main__":
    app.run(debug=True)
