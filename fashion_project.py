"""
This is the code for the project. Before running, make sure to 
    pip install numpy scikit-learn matplotlib
    python fashion_project.py --quick     # ~1-2 min smoke test on a small subset
    python fashion_project.py             # the real run (slow: let it finish)

Methods (based on the hw):
    nearest_centroid  HW2 Problem 1  (sklearn NearestCentroid; no hyperparameters)
    knn HW2 Problem 2  (tune k, like the "error vs k" plot in 2.2)
    logreg HW2 Problem 3 / HW3 Problem 2.2  (tune the regularization C, like 3.5)
    mlp HW3 Problem 2  (MLPClassifier; tune hidden layer size, learning rate)

"""
import argparse
import csv
import gzip
import itertools
import json
import os
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings("ignore", category=Warning)  # hides sklearn ConvergenceWarning spam

seed = 1234  # same idea as the seed in hw: makes results reproducible
CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

MODELS = {
    "nearest_centroid": (lambda **p: NearestCentroid(), {}),
    "knn": (lambda **p: KNeighborsClassifier(**p),
            {"n_neighbors": [1, 5, 10, 50]}),
    "logreg": (lambda **p: LogisticRegression(max_iter=200, random_state=seed, **p),
               {"C": [0.01, 0.1, 1.0]}),
    "mlp": (lambda **p: MLPClassifier(activation="relu", solver="adam", batch_size=256,
                                      max_iter=50, early_stopping=True,
                                      random_state=seed, **p),
            {"hidden_layer_sizes": [(64,), (128,), (128, 64)],
             "learning_rate_init": [0.001, 0.01]}),
}


def build(name, params):
    """Make a fresh, untrained model with the given hyperparameters."""
    return MODELS[name][0](**params)


# Loading and splitting the data
def load_idx(path, kind):
    """Read the dataset files in data/fashion (same job as utils/mnist_reader.py)."""
    with gzip.open(os.path.join(path, f"{kind}-labels-idx1-ubyte.gz"), "rb") as f:
        y = np.frombuffer(f.read(), dtype=np.uint8, offset=8)
    with gzip.open(os.path.join(path, f"{kind}-images-idx3-ubyte.gz"), "rb") as f:
        X = np.frombuffer(f.read(), dtype=np.uint8, offset=16).reshape(len(y), 784)
    return X, y


def get_data(data_dir, quick):
    X, y = load_idx(data_dir, "train")        # 60,000 official training images
    X_test, y_test = load_idx(data_dir, "t10k")  # 10,000 official test images (kept untouched)
    if quick:  # tiny subset so you can check the pipeline fast
        X, y, X_test, y_test = X[:6000], y[:6000], X_test[:2000], y_test[:2000]
    # Split the training data 80% train / 20% validation (like train_test_split in HW1-HW3).
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed, shuffle=True)
    scale = lambda a: a.astype(np.float32) / 255.0  # pixels 0..255 -> 0..1
    return dict(X_tr=scale(X_tr), y_tr=y_tr, X_val=scale(X_val), y_val=y_val,
                X_test=scale(X_test), y_test=y_test, X_all=scale(X), y_all=y)



# Section 2: look at the data

def explore(d, fig_dir):
    X, y = d["X_all"], d["y_all"]
    rng = np.random.RandomState(seed)

    fig, axes = plt.subplots(10, 8, figsize=(8, 10))  # 8 random examples per class
    for c in range(10):
        idx = rng.choice(np.where(y == c)[0], 8, replace=False)
        for j, i in enumerate(idx):
            ax = axes[c, j]
            ax.imshow(X[i].reshape(28, 28), cmap="gray")
            ax.axis("off")
            if j == 0:
                ax.set_title(CLASS_NAMES[c], fontsize=7, loc="left")
    plt.tight_layout(); plt.savefig(f"{fig_dir}/01_samples.png", dpi=150); plt.close()

    fig, axes = plt.subplots(2, 5, figsize=(10, 4.5))  # average image per class (= the centroids!)
    for c, ax in enumerate(axes.ravel()):
        ax.imshow(X[y == c].mean(axis=0).reshape(28, 28), cmap="gray")
        ax.set_title(CLASS_NAMES[c], fontsize=9); ax.axis("off")
    plt.tight_layout(); plt.savefig(f"{fig_dir}/02_mean_images.png", dpi=150); plt.close()

    plt.figure(figsize=(8, 3.5))  # how many images of each class in train / val / test
    w = 0.27
    for k, (lab, yy) in enumerate([("train", d["y_tr"]), ("val", d["y_val"]), ("test", d["y_test"])]):
        plt.bar(np.arange(10) + (k - 1) * w, np.bincount(yy, minlength=10), w, label=lab)
    plt.xticks(range(10), CLASS_NAMES, rotation=45, ha="right", fontsize=8)
    plt.ylabel("# images"); plt.legend(); plt.tight_layout()
    plt.savefig(f"{fig_dir}/03_class_counts.png", dpi=150); plt.close()

    stats = {"n_train": len(d["y_tr"]), "n_val": len(d["y_val"]), "n_test": len(d["y_test"]),
             "pixel_mean": float(X.mean()), "pixel_std": float(X.std()),
             "train_class_counts": np.bincount(d["y_tr"], minlength=10).tolist()}
    print("Data summary:", json.dumps(stats))
    return stats


# Section 4: tune on the VALIDATION set
def error_rate(model, X, y):
    return 1 - accuracy_score(y, model.predict(X))


def tune(name, d, log_rows):
    """Try every combination of hyperparameters; return the best one by validation accuracy."""
    grid = MODELS[name][1]
    keys = list(grid)
    best_acc, best_params = -1, None
    for values in itertools.product(*[grid[k] for k in keys]):
        params = dict(zip(keys, values))
        t0 = time.time()
        model = build(name, params).fit(d["X_tr"], d["y_tr"])
        val_acc = accuracy_score(d["y_val"], model.predict(d["X_val"]))
        print(f"  [{name}] {params} -> val acc {val_acc:.4f} ({time.time() - t0:.0f}s)")
        log_rows.append([name, json.dumps(params), round(val_acc, 4), round(time.time() - t0, 1)])
        if val_acc > best_acc:
            best_acc, best_params = val_acc, params
    return best_params, best_acc


def knn_error_vs_k(d, fig_dir, ks):
    """Same plot as HW2 Problem 2.2: train error vs validation error as k grows (log x-axis)."""
    tr_err, val_err = [], []
    n_check = min(5000, len(d["y_tr"]))  # measure train error on 5000 images to keep it fast
    for k in ks:
        m = KNeighborsClassifier(n_neighbors=k).fit(d["X_tr"], d["y_tr"])
        tr_err.append(error_rate(m, d["X_tr"][:n_check], d["y_tr"][:n_check]))
        val_err.append(error_rate(m, d["X_val"], d["y_val"]))
    plt.figure(figsize=(6, 4.5))
    plt.semilogx(ks, tr_err, "ro-", label="train error")
    plt.semilogx(ks, val_err, "go-", label="validation error")
    plt.xlabel("k (number of neighbors)"); plt.ylabel("error rate")
    plt.title("kNN error vs k"); plt.legend(); plt.tight_layout()
    plt.savefig(f"{fig_dir}/08_knn_error_vs_k.png", dpi=150); plt.close()



# Section 5: final exam on the TEST set 

def final_eval(name, params, d, res_dir):
    """Refit on train+validation with the chosen hyperparameters, then score on test once."""
    X_fit = np.vstack([d["X_tr"], d["X_val"]])
    y_fit = np.concatenate([d["y_tr"], d["y_val"]])
    t0 = time.time()
    model = build(name, params).fit(X_fit, y_fit)
    fit_time = time.time() - t0
    n_check = min(10000, len(y_fit))  # train accuracy measured on 10000 training images (fast for kNN)
    train_acc = accuracy_score(y_fit[:n_check], model.predict(X_fit[:n_check]))
    pred = model.predict(d["X_test"])
    np.save(f"{res_dir}/preds_{name}.npy", pred)
    return dict(model=name, params=params, train_acc=train_acc,
                test_acc=accuracy_score(d["y_test"], pred), fit_time_s=fit_time)


def learning_curve(name, params, d, sizes):
    """Like HW3 Problem 2.2/2.3: train on the first n rows, record train and validation error."""
    tr_err, val_err = [], []
    for n in sizes:
        n = min(n, len(d["y_tr"]))
        m = build(name, params).fit(d["X_tr"][:n], d["y_tr"][:n])
        k = min(n, 5000)
        tr_err.append(error_rate(m, d["X_tr"][:k], d["y_tr"][:k]))
        val_err.append(error_rate(m, d["X_val"], d["y_val"]))
    return tr_err, val_err


# Sections 5 and 6: tables, confusion matrix, mistakes
def analyze(d, res_dir, fig_dir):
    metrics = {}
    for fn in os.listdir(res_dir):
        if fn.startswith("metrics_") and fn.endswith(".json"):
            m = json.load(open(os.path.join(res_dir, fn)))
            metrics[m["model"]] = m
    if not metrics:
        print("No metrics found."); return
    y_test = d["y_test"]
    preds = {n: np.load(f"{res_dir}/preds_{n}.npy") for n in metrics}
    order = sorted(metrics, key=lambda n: -metrics[n]["test_acc"])

    with open(f"{res_dir}/results_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "best_hyperparameters", "val_acc", "train_acc", "test_acc"])
        for n in order:
            m = metrics[n]
            w.writerow([n, json.dumps(m["params"]), m.get("val_acc", ""),
                        round(m["train_acc"], 4), round(m["test_acc"], 4)])
    print("\n=== TEST RESULTS ===")
    for n in order:
        m = metrics[n]
        print(f"{n:17s} train {m['train_acc']:.4f}   test {m['test_acc']:.4f}   {m['params']}")

    plt.figure(figsize=(7, 4))
    x = np.arange(len(order))
    plt.bar(x - 0.2, [metrics[n]["train_acc"] for n in order], 0.4, label="train")
    plt.bar(x + 0.2, [metrics[n]["test_acc"] for n in order], 0.4, label="test")
    plt.xticks(x, order, rotation=20, ha="right")
    plt.ylim(0.5, 1.01); plt.ylabel("accuracy"); plt.legend(); plt.tight_layout()
    plt.savefig(f"{fig_dir}/04_test_accuracy.png", dpi=150); plt.close()

    # Confusion matrix of the best model (same idea as HW2 Problem 1.3)
    best = order[0]
    cm = confusion_matrix(y_test, preds[best])
    cmn = cm / cm.sum(axis=1, keepdims=True)
    plt.figure(figsize=(7.5, 6.5))
    plt.imshow(cmn, cmap="Blues"); plt.colorbar(label="fraction of true class")
    plt.xticks(range(10), CLASS_NAMES, rotation=60, ha="right", fontsize=8)
    plt.yticks(range(10), CLASS_NAMES, fontsize=8)
    for i in range(10):
        for j in range(10):
            if cm[i, j] > 0:
                plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=6,
                         color="white" if cmn[i, j] > 0.5 else "black")
    plt.xlabel("predicted"); plt.ylabel("true"); plt.title(f"Confusion matrix: {best}")
    plt.tight_layout(); plt.savefig(f"{fig_dir}/05_confusion_{best}.png", dpi=150); plt.close()

    per_class = cm.diagonal() / cm.sum(axis=1)
    print(f"\nPer-class test accuracy ({best}), worst first:")
    for c in np.argsort(per_class):
        print(f"  {CLASS_NAMES[c]:12s} {per_class[c]:.3f}")
    off = cm.copy(); np.fill_diagonal(off, 0)
    print("Most common confusions (true -> predicted: count):")
    for k in np.argsort(off.ravel())[::-1][:5]:
        i, j = divmod(k, 10)
        print(f"  {CLASS_NAMES[i]} -> {CLASS_NAMES[j]}: {off[i, j]}")

    # Do the models make the same mistakes? (the assignment's "error overlap" question)
    errs = {n: preds[n] != y_test for n in order}
    with open(f"{res_dir}/error_overlap.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row model A", "fraction of A's errors that model B (column) also gets wrong"])
        w.writerow([""] + order)
        for a in order:
            w.writerow([a] + [round(float((errs[a] & errs[b]).sum() / max(errs[a].sum(), 1)), 3)
                              for b in order])
    print(f"\nError overlap table saved to {res_dir}/error_overlap.csv")

    # Pictures of mistakes by the best model (for the Insights section)
    wrong = np.where(errs[best])[0]
    pick = np.random.RandomState(seed).choice(wrong, min(24, len(wrong)), replace=False)
    fig, axes = plt.subplots(3, 8, figsize=(12, 5))
    for ax, i in zip(axes.ravel(), pick):
        ax.imshow(d["X_test"][i].reshape(28, 28), cmap="gray")
        ax.set_title(f"True: {CLASS_NAMES[y_test[i]]}\nPred: {CLASS_NAMES[preds[best][i]]}", fontsize=6)
        ax.axis("off")
    plt.tight_layout(); plt.savefig(f"{fig_dir}/07_misclassified_{best}.png", dpi=150); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/fashion")
    ap.add_argument("--quick", action="store_true", help="small subset, just to check it runs")
    ap.add_argument("--models", nargs="*", default=list(MODELS), choices=list(MODELS),
                    help="run only some methods, e.g. --models knn logreg")
    ap.add_argument("--no-learning-curves", action="store_true")
    ap.add_argument("--analyze-only", action="store_true",
                    help="skip training; rebuild tables/figures from saved results")
    args = ap.parse_args()

    out = "out_quick" if args.quick else "out"
    res_dir, fig_dir = f"{out}/results", f"{out}/figures"
    os.makedirs(res_dir, exist_ok=True); os.makedirs(fig_dir, exist_ok=True)

    d = get_data(args.data, args.quick)
    if args.analyze_only:
        analyze(d, res_dir, fig_dir); return

    json.dump(explore(d, fig_dir), open(f"{res_dir}/data_stats.json", "w"), indent=2)

    log_rows, curves = [], {}
    sizes = [100, 500, 2000, 8000, 24000, 48000] if not args.quick else [100, 500, 1500, 4800]
    for name in args.models:
        print(f"\n=== {name} ===")
        best_params, best_val = tune(name, d, log_rows)
        print(f"  best: {best_params} (val acc {best_val:.4f})")
        m = final_eval(name, best_params, d, res_dir)
        m["val_acc"] = round(best_val, 4)
        json.dump(m, open(f"{res_dir}/metrics_{name}.json", "w"), indent=2)
        if name == "knn":
            knn_error_vs_k(d, fig_dir, [1, 2, 5, 10, 50, 100])
        if not args.no_learning_curves:
            curves[name] = learning_curve(name, best_params, d, sizes)
        with open(f"{res_dir}/tuning_log.csv", "w", newline="") as f:  # save progress as we go
            w = csv.writer(f)
            w.writerow(["model", "params", "val_acc", "seconds"])
            w.writerows(log_rows)

    if curves:  # like HW3 Problem 2.3: solid = train error, dashed = validation error
        plt.figure(figsize=(7, 5))
        for i, (name, (tr, va)) in enumerate(curves.items()):
            c = f"C{i}"
            plt.plot(sizes, tr, "o-", color=c, label=f"{name} train")
            plt.plot(sizes, va, "s--", color=c, label=f"{name} validation")
        plt.xscale("log"); plt.xlabel("Number of training points"); plt.ylabel("Error rate")
        plt.legend(fontsize=7); plt.grid(alpha=0.3); plt.tight_layout()
        plt.savefig(f"{fig_dir}/06_learning_curves.png", dpi=150); plt.close()
        json.dump({"sizes": sizes, "curves": curves}, open(f"{res_dir}/learning_curves.json", "w"))

    analyze(d, res_dir, fig_dir)


if __name__ == "__main__":
    main()
