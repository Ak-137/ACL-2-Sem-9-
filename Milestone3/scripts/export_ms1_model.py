"""Save the Milestone 1 podium model to files, once (Phase 0, decision D5).

The MS1 notebook (../f1_podium.ipynb, the same code as the submitted acl-milestone-1.ipynb) never saved its model,
and Milestone 3 must load it from a file instead of retraining it. This script runs an unchanged copy of the
notebook in a scratch folder (.export_run/, git-ignored, so the MS1 files in the repo are not touched) and then
runs one extra cell that writes:

  models/podium_model.joblib   the fitted final pipeline (median imputer + missing indicators + scaler + logistic
                               regression), the 18 features, the decision threshold, the training rows (background of
                               the SHAP masker and of LIME), the MS1 global SHAP findings, the valid input ranges and
                               three check rows with their MS1 probabilities
  data/feature_table.csv       every modelling row 2003-2024: ids, the 18 leakage-safe pre-race features, podium and
                               the actual finishing position (used to pre-fill the prediction form)

Run from the Milestone3 folder:   .venv\\Scripts\\python scripts\\export_ms1_model.py
"""
import os
import shutil
import sys
import time
from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

M3 = Path(__file__).resolve().parents[1]           # Milestone3/
REPO = M3.parent
NOTEBOOK = REPO / "f1_podium.ipynb"
RUN_DIR = M3 / ".export_run"

EXPORT_CELL = r'''
# ---- Milestone 3 export (added by Milestone3/scripts/export_ms1_model.py; not part of the MS1 notebook) ----
import joblib, sklearn
from pathlib import Path

OUT = Path(r"__M3__")
(OUT / "models").mkdir(exist_ok=True)
(OUT / "data").mkdir(exist_ok=True)

# the final model of Phase 10 and its pieces
pipeline = FINAL_MODEL
prep, model = pipeline.named_steps["prep"], pipeline.named_steps["model"]
columns = list(prep.get_feature_names_out())

# MS1 global SHAP findings of the final model: mean |SHAP| on the test seasons (Phase 9) + direction of the effect
global_shap = lr_shap.abs().mean().sort_values(ascending=False)
direction = {f: ("higher value -> higher podium probability" if model.coef_[0][columns.index(f)] > 0
                 else "higher value -> lower podium probability") for f in FEATURES}

# valid input ranges, justified from the training seasons (decision D25)
ranges = X["train"].describe(percentiles=[0.01, 0.99]).T[["min", "1%", "99%", "max"]]

# three check rows: the Phase 10 complete record + two other test rows, with the probability MS1 gives them
check_rows = [{"record": complete_record, "probability": float(p_complete), "note": "Phase 10 demonstration 1"}]
for pos in [10, 500]:
    rec = {f: (None if pd.isna(v) else float(v)) for f, v in X["test"].iloc[pos].items()}
    check_rows.append({"record": rec, "probability": float(pipeline.predict_proba(X["test"].iloc[[pos]])[0, 1]),
                       "note": f"test row {pos}"})

bundle = {
    "pipeline": pipeline,
    "features": FEATURES,
    "feature_groups": GROUPS,
    "threshold": float(FINAL_THRESHOLD),
    "X_train": X["train"].copy(),
    "train_medians": X["train"].median(),
    "global_shap": global_shap,
    "direction": direction,
    "ranges": ranges,
    "check_rows": check_rows,
    "seed": SEED,
    "shap_setup": "shap.LinearExplainer(model, shap.maskers.Independent(prep.transform(X_train), max_samples=1000)); "
                  "missing-indicator values added to their feature",
    "lime_setup": "LimeTabularExplainer(X_train.fillna(train_medians).values, feature_names=features, "
                  "class_names=['no podium','podium'], mode='classification', discretize_continuous=True, "
                  "random_state=seed); num_features=10, num_samples=5000",
    "versions": {"scikit-learn": sklearn.__version__, "shap": shap.__version__, "pandas": pd.__version__,
                 "numpy": np.__version__},
}
joblib.dump(bundle, OUT / "models" / "podium_model.joblib", compress=3)

# feature table for pre-filling the prediction form: modelling rows + the actual finishing position
finish_cols = [c for c in ["positionOrder", "position"] if c in fe.columns]
feature_table = model_table.merge(fe[["raceId", "driverId"] + finish_cols], on=["raceId", "driverId"], how="left",
                                  validate="one_to_one")
feature_table.to_csv(OUT / "data" / "feature_table.csv", index=False)

# checks: the saved pipeline reproduces MS1, and the SHAP values add up to the model output
reloaded = joblib.load(OUT / "models" / "podium_model.joblib")
for row in reloaded["check_rows"]:
    p = float(reloaded["pipeline"].predict_proba(pd.DataFrame([row["record"]]).astype(float)[FEATURES])[0, 1])
    assert abs(p - row["probability"]) < 1e-9, row["note"]
explanation = lr_explainer(prep.transform(X["test"].iloc[:50]))
assert np.allclose(np.ravel(explanation.base_values)[0] + explanation.values.sum(axis=1),
                   model.decision_function(prep.transform(X["test"].iloc[:50])), atol=1e-6)
print("EXPORT OK | threshold", round(FINAL_THRESHOLD, 3), "| check P(podium) =", round(p_complete, 3),
      "| feature table rows:", len(feature_table), "| versions:", bundle["versions"])
'''


def main():
    if not NOTEBOOK.exists():
        sys.exit(f"MS1 notebook not found: {NOTEBOOK}")
    # a scratch copy of the raw data, so the notebook's outputs (data/processed, figures) stay out of the repo
    if RUN_DIR.exists():
        shutil.rmtree(RUN_DIR)
    shutil.copytree(REPO / "data" / "raw", RUN_DIR / "data" / "raw")

    # the notebook kernel starts the first `python` on PATH: put this environment's Python first, so the notebook
    # runs with the same packages (and the same scikit-learn) as the app
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")

    nb = nbformat.read(NOTEBOOK, as_version=4)
    nb.cells.append(nbformat.v4.new_code_cell(EXPORT_CELL.replace("__M3__", str(M3))))
    start = time.time()
    print(f"running {len(nb.cells)} cells of {NOTEBOOK.name} in {RUN_DIR} ...", flush=True)
    executor = ExecutePreprocessor(timeout=3600, kernel_name="python3")
    try:
        executor.preprocess(nb, {"metadata": {"path": str(RUN_DIR)}})
    finally:
        nbformat.write(nb, RUN_DIR / "f1_podium_executed.ipynb")    # kept for debugging
    last = nb.cells[-1].get("outputs", [])
    print("".join(o.get("text", "") for o in last if o.get("output_type") == "stream"))
    print(f"done in {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
