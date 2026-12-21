"""Diabetes progression regression: EDA, model comparison and evaluation."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
ROOT = Path(__file__).parent
OUT = ROOT / "reports"
FIG = OUT / "figures"


def save(name):
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=160)
    plt.close()


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    data = load_diabetes(as_frame=True, scaled=False)
    X, y = data.data, data.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)

    # Explore training data only
    y_train.plot.hist(bins=25, title="Target: disease progression")
    save("target_distribution.png")
    X_train.corrwith(y_train).sort_values().plot.barh(title="Correlation with target")
    save("correlations.png")

    models = {
        "Baseline (mean)": DummyRegressor(),
        "Linear Regression": LinearRegression(),
        "Ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=[0.01, 0.1, 1, 10, 100])),
        "Lasso": make_pipeline(StandardScaler(), LassoCV(random_state=SEED)),
        "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=5, random_state=SEED),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100, learning_rate=0.05, max_depth=2, random_state=SEED),
    }

    cv = KFold(5, shuffle=True, random_state=SEED)
    scoring = {"mae": "neg_mean_absolute_error",
               "rmse": "neg_root_mean_squared_error", "r2": "r2"}
    rows = []
    for name, model in models.items():
        s = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring)
        rows.append({"model": name, "mae": -s["test_mae"].mean(),
                     "rmse": -s["test_rmse"].mean(), "r2": s["test_r2"].mean()})
    results = pd.DataFrame(rows).sort_values("rmse")
    results.to_csv(OUT / "cv_results.csv", index=False)
    print(results.round(3).to_string(index=False))

    best_name = results.iloc[0]["model"]
    best = models[best_name].fit(X_train, y_train)
    pred = best.predict(X_test)
    metrics = {"best_model": best_name,
               "mae": mean_absolute_error(y_test, pred),
               "rmse": root_mean_squared_error(y_test, pred),
               "r2": r2_score(y_test, pred),
               "n_samples": len(X), "n_features": X.shape[1],
               "n_train": len(X_train), "n_test": len(X_test),
               "target_min": float(y.min()), "target_max": float(y.max()),
               "missing_values": int(X.isna().sum().sum())}

    plt.scatter(y_test, pred)
    plt.plot([y.min(), y.max()], [y.min(), y.max()], "k--")
    plt.xlabel("Actual"), plt.ylabel("Predicted"), plt.title("Actual vs predicted (test)")
    save("actual_vs_predicted.png")

    plt.scatter(pred, y_test - pred)
    plt.axhline(0, color="k", linestyle="--")
    plt.xlabel("Predicted"), plt.ylabel("Residual"), plt.title("Residuals (test)")
    save("residuals.png")

    imp = permutation_importance(best, X_test, y_test, n_repeats=20, random_state=SEED)
    pd.Series(imp.importances_mean, index=X.columns).sort_values().plot.barh(
        title="Permutation importance (test set)")
    save("feature_importance.png")

    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
