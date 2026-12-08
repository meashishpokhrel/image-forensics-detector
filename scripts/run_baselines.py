"""Classical baselines: 79 hand-crafted features + SVM (RBF) / XGBoost.

    python scripts/run_baselines.py --dataset cifake
    python scripts/run_baselines.py --dataset genimage
    python scripts/run_baselines.py --dataset iffi        (17-way filter classification)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forensics.config import CKPT, DATA, GENERATORS, RESULTS, SEED, save_json  # noqa: E402
from forensics.data import genimage_items, iffi_items, load_cifake  # noqa: E402
from forensics.features import extract_many  # noqa: E402
from forensics.metrics import binary_metrics, multiclass_metrics, topk_accuracy  # noqa: E402

FEAT_DIR = DATA / "features"
FEATURE_NAMES = (
    [f"rgb_mean_{c}" for c in "RGB"] + [f"rgb_std_{c}" for c in "RGB"]
    + [f"hsv_mean_{c}" for c in "HSV"] + [f"hsv_std_{c}" for c in "HSV"]
    + [f"hue_hist_{i}" for i in range(12)] + [f"sat_hist_{i}" for i in range(6)] + [f"val_hist_{i}" for i in range(6)]
    + ["grad_mean", "grad_std", "grad_p50", "grad_p90", "edge_density"]
    + [f"lbp_{i}" for i in range(10)] + [f"spectrum_r{i}" for i in range(16)] + ["hf_energy"]
    + ["res_std", "res_absmean", "res_kurtosis", "res_skew", "res_std_R", "res_std_G", "res_std_B"]
    + ["dark_clip", "bright_clip", "blockiness_h", "blockiness_v"]
)


def cached(name, fn):
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    path = FEAT_DIR / f"hand_{name}.npz"
    if path.exists():
        d = np.load(path)
        return d["X"], d["y"]
    t0 = time.time()
    X, y = fn()
    np.savez(path, X=X, y=y)
    print(f"  features {name}: {X.shape} in {time.time() - t0:.0f}s", flush=True)
    return X, y


def from_items(items):
    return extract_many(paths=[p for p, _ in items]), np.array([l for _, l in items])


def get_splits(dataset):
    if dataset == "cifake":
        out = {}
        for s in ("train", "val", "test"):
            out[s] = cached(f"cifake_{s}", lambda s=s: (extract_many(images=list(load_cifake(s)[0])), load_cifake(s)[1]))
        return out
    if dataset == "genimage":
        out = {s: cached(f"genimage_{s}", lambda s=s: from_items(genimage_items(s))) for s in ("train", "val")}
        for g in GENERATORS:
            out[f"test/{g}"] = cached(f"genimage_test_{g}", lambda g=g: from_items(genimage_items("test", g)))
        return out
    out = {s: cached(f"iffi_{s}", lambda s=s: from_items(iffi_items(s)[0])) for s in ("train", "val", "test")}
    return out


def fit_svm(Xtr, ytr, Xva, yva, multiclass=False, max_train=20000):
    rng = np.random.default_rng(SEED)
    if len(Xtr) > max_train:  # RBF-SVM is O(n^2): subsample for tractability
        idx = rng.choice(len(Xtr), max_train, replace=False)
        Xtr, ytr = Xtr[idx], ytr[idx]
    best, best_c = None, None
    for C in (1.0, 10.0):
        clf = make_pipeline(StandardScaler(), SVC(C=C, kernel="rbf", gamma="scale",
                                                  decision_function_shape="ovr"))
        clf.fit(Xtr, ytr)
        acc = (clf.predict(Xva) == yva).mean()
        print(f"    SVM C={C}: val acc {100 * acc:.2f}", flush=True)
        if best is None or acc > best[0]:
            best, best_c = (acc, clf), C
    return best[1], {"C": best_c, "n_train": int(len(Xtr))}


def fit_xgb(Xtr, ytr, Xva, yva, n_classes=2):
    clf = XGBClassifier(n_estimators=600, max_depth=6, learning_rate=0.08, subsample=0.8,
                        colsample_bytree=0.8, tree_method="hist", random_state=SEED, n_jobs=6,
                        early_stopping_rounds=40,
                        objective="binary:logistic" if n_classes == 2 else "multi:softprob",
                        eval_metric="logloss" if n_classes == 2 else "mlogloss")
    clf.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    return clf, {"best_iteration": int(clf.best_iteration), "n_train": int(len(Xtr))}


def score_binary(clf, X, kind):
    if kind == "svm":
        return 1 / (1 + np.exp(-clf.decision_function(X)))  # monotone -> AUC is exact, 0.5 = SVM boundary
    return clf.predict_proba(X)[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["cifake", "genimage", "iffi"], required=True)
    args = ap.parse_args()
    splits = get_splits(args.dataset)
    Xtr, ytr = splits["train"]
    Xva, yva = splits["val"]
    res = {"n_features": int(Xtr.shape[1])}
    preds = RESULTS / "preds"
    preds.mkdir(exist_ok=True)

    if args.dataset == "iffi":
        _, classes = iffi_items("train")
        Xte, yte = splits["test"]
        for kind in ("svm", "xgb"):
            t0 = time.time()
            clf, info = fit_svm(Xtr, ytr, Xva, yva, True) if kind == "svm" else fit_xgb(Xtr, ytr, Xva, yva, len(classes))
            pred = clf.predict(Xte)
            m = multiclass_metrics(yte, pred)
            if kind == "xgb":
                m["top3"] = topk_accuracy(yte, clf.predict_proba(Xte), 3)
            res[kind] = {**info, "train_time_s": time.time() - t0, "test": m}
            print(f"[iffi/{kind}] acc {m['acc']:.2f} macro-F1 {m['macro_f1']:.2f}", flush=True)
            joblib.dump(clf, CKPT / f"iffi_handcrafted_{kind}.joblib")
        save_json(res, RESULTS / "baseline_iffi.json")
        return

    for kind in ("svm", "xgb"):
        t0 = time.time()
        clf, info = fit_svm(Xtr, ytr, Xva, yva) if kind == "svm" else fit_xgb(Xtr, ytr, Xva, yva)
        entry = {**info, "train_time_s": time.time() - t0}
        if args.dataset == "cifake":
            Xte, yte = splits["test"]
            p = score_binary(clf, Xte, kind)
            entry["test"] = binary_metrics(yte, p)
            np.savez(preds / f"cifake_handcrafted_{kind}.npz", y=yte, p=p)
            print(f"[cifake/{kind}] {entry['test']}", flush=True)
        else:
            entry["test"] = {}
            for g in GENERATORS:
                Xte, yte = splits[f"test/{g}"]
                p = score_binary(clf, Xte, kind)
                entry["test"][g] = binary_metrics(yte, p)
                np.savez(preds / f"genimage_handcrafted_{kind}_{g}.npz", y=yte, p=p)
                print(f"[genimage/{kind}] {g:24s} acc {entry['test'][g]['acc']:.2f} auc {entry['test'][g]['auc']:.4f}", flush=True)
        if kind == "xgb":
            imp = clf.feature_importances_
            order = np.argsort(-imp)[:12]
            entry["top_features"] = [(FEATURE_NAMES[i], float(imp[i])) for i in order]
        res[kind] = entry
        joblib.dump(clf, CKPT / f"{args.dataset}_handcrafted_{kind}.joblib")
    save_json(res, RESULTS / f"baseline_{args.dataset}.json")


if __name__ == "__main__":
    main()
