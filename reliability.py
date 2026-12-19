"""
reliability.py
Person 3's toolkit: calibration, uncertainty, conformal prediction, the
decision layer, bootstrap confidence intervals and the difficult-case subsets.

Like evaluate.py (Person 1), every function works on SAVED probabilities /
logits + labels, never on a model, so all of it runs on a laptop without a GPU.
The only GPU part of Person 3's work (MC dropout and test-set inference) is in
person3_kaggle.py.

Contents
  B4  temperature scaling ....... fit_temperature, scale_logits, scale_probs
  B5  uncertainty ............... ensemble_probs, msp, entropy, mutual_information,
                                  confidence_score, aurc
  B6  decision layer ............ malignant_score, malignancy_threshold,
                                  abstention_threshold, decide, system_metrics,
                                  metrics_at_coverage_safe
      conformal sets ............ lac_threshold / lac_sets, aps_threshold / aps_sets,
                                  set_metrics
  stats ......................... fast metric functions, paired_bootstrap
  difficult cases ............... baseline_difficult, top_uncertain

Notation: probs is (N, 7), rows sum to 1, class order from classes.json.
"""

import math

import numpy as np
from scipy.optimize import minimize_scalar

import evaluate as ev

MALIGNANT = ev.MALIGNANT                 # [0, 2, 3] = mel, bcc, akiec
NUM_CLASSES = ev.NUM_CLASSES
EPS = 1e-12

# action codes of the decision layer
AUTO, DEFER, SUSPICIOUS = 0, 1, 2
ACTION_NAMES = {AUTO: "auto (benign answer)", DEFER: "defer to doctor",
                SUSPICIOUS: "suspicious: refer"}


# =============================================================== basics

def probs_to_logits(probs):
    """log-probabilities. softmax(log p) = p, so any function written for
    logits (evaluate.compute_metrics, temperature scaling, the plots) also
    works for averaged probabilities such as an ensemble's."""
    return np.log(np.clip(probs, EPS, 1.0))


def ensemble_probs(list_of_logits):
    """Deep ensemble: average the SOFTMAX PROBABILITIES of the members
    (Lakshminarayanan et al., 2017), not their logits."""
    return np.mean([ev.softmax(np.asarray(z, dtype=np.float64)) for z in list_of_logits], axis=0)


# ===================================================== B4 temperature

def fit_temperature(logits, labels, bounds=(0.05, 20.0)):
    """Learn ONE number T that minimises the NLL of softmax(logits / T).

    Guo et al. (2017). NLL is a smooth one-dimensional function of log T,
    so a bounded scalar search is enough (no learning rate, no epochs).
    T > 1 softens over-confident outputs, T < 1 sharpens under-confident ones.
    Works on log-probabilities too (for the ensemble / MC dropout: "pool,
    then calibrate", Rahaman & Thiery, 2021).
    """
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels)

    def loss(log_t):
        return ev.nll(ev.softmax(z / math.exp(log_t)), y)

    res = minimize_scalar(loss, bounds=(math.log(bounds[0]), math.log(bounds[1])),
                          method="bounded", options={"xatol": 1e-7})
    t = float(math.exp(res.x))
    if not (bounds[0] * 1.01 < t < bounds[1] / 1.01):
        print(f"WARNING: temperature {t:.3f} hit the search bound {bounds}")
    return t


def scale_logits(logits, t):
    return np.asarray(logits, dtype=np.float64) / t


def scale_probs(probs, t):
    """Temperature-scale averaged probabilities: softmax(log p / T)."""
    return ev.softmax(probs_to_logits(probs) / t)


# ===================================================== B5 uncertainty

def msp(probs):
    """Maximum softmax probability (confidence). High = sure."""
    return probs.max(axis=1)


def entropy(probs):
    """Predictive entropy, 0 (certain) .. log 7 = 1.95 (uniform). High = unsure."""
    return ev.entropy(probs)


def mutual_information(member_probs):
    """Disagreement between ensemble members / MC-dropout passes.

    member_probs: (M, N, K). MI = H(mean of members) - mean of H(member).
    It is 0 when all members agree (even if each is unsure), large when they
    are each confident but disagree: the "model does not know" part
    (epistemic uncertainty; Depeweg et al., 2018; Gal, 2016).
    """
    mean = member_probs.mean(axis=0)
    return entropy(mean) - np.mean([entropy(p) for p in member_probs], axis=0)


def confidence_score(probs, kind):
    """A score where HIGHER = MORE CONFIDENT, for ranking and thresholds.
    kind: "msp" or "entropy" (negative entropy)."""
    if kind == "msp":
        return msp(probs)
    if kind == "entropy":
        return -entropy(probs)
    raise ValueError(kind)


def aurc(probs, labels, kind="msp"):
    """Area under the risk-coverage curve (lower = better), using evaluate.py."""
    correct = probs.argmax(1) == labels
    return ev.risk_coverage(confidence_score(probs, kind), correct)[2]


# ================================================ B6 malignancy flag

def malignant_score(probs):
    """P(melanoma) + P(BCC) + P(AKIEC): the probability the lesion is a cancer."""
    return probs[:, MALIGNANT].sum(axis=1)


def malignancy_threshold(cal_probs, cal_labels, target_recall=0.90):
    """Threshold tau so that 'flag if malignant_score >= tau' catches at least
    `target_recall` of malignant lesions, with a finite-sample guarantee.

    Class-conditional (Mondrian) split conformal (Vovk et al., 2005;
    Sadinle et al., 2019): take the n malignant validation images, sort their
    scores, and set tau to the k-th smallest with k = floor((n+1) * alpha),
    alpha = 1 - target_recall. For a new malignant image that is exchangeable
    with the calibration ones, P(score < tau) <= k/(n+1) <= alpha, so the
    expected recall is >= target_recall. With n = 44 validation cancers and
    alpha = 0.1, k = 4: tau is the 4th-lowest cancer score.
    Naively picking "the score at 90% on validation" has no such guarantee and,
    with 44 cancers, depends on about 4 images.
    Returns (tau, info dict).
    """
    s = np.sort(malignant_score(cal_probs)[np.isin(cal_labels, MALIGNANT)])
    n, alpha = len(s), 1 - target_recall
    k = int(math.floor((n + 1) * alpha))
    if k < 1:
        tau, guaranteed = float(s[0]), False
    else:
        tau, guaranteed = float(s[k - 1]), True
    info = {"n_malignant_val": int(n), "k": k, "alpha": alpha, "guarantee": guaranteed,
            "guaranteed_miss_rate_bound": k / (n + 1) if guaranteed else None,
            "val_recall": float((s >= tau).mean())}
    return tau, info


def abstention_threshold(cal_probs, kind="msp", target_coverage=0.90):
    """Confidence threshold so that on validation `target_coverage` of images
    are answered and the least confident (1 - target_coverage) are deferred."""
    c = confidence_score(cal_probs, kind)
    return float(np.quantile(c, 1 - target_coverage, method="lower"))


def decide(probs, tau_mal, tau_conf, kind="msp"):
    """The decision layer. One action per image, in this order of priority:

      1. SUSPICIOUS  if malignant_score >= tau_mal, or the top class is malignant
                     (safety first: a possible cancer is never hidden behind
                     "uncertain"; it is always referred)
      2. DEFER       else, if confidence < tau_conf ("I am not sure")
      3. AUTO        else: the model's benign diagnosis is given
    """
    susp = (malignant_score(probs) >= tau_mal) | np.isin(probs.argmax(1), MALIGNANT)
    unsure = confidence_score(probs, kind) < tau_conf
    action = np.full(len(probs), AUTO)
    action[unsure] = DEFER
    action[susp] = SUSPICIOUS
    return action


def system_metrics(probs, labels, action):
    """What the decision layer does to patients.

    malignant_caught        cancers flagged as suspicious (sensitivity of the flag)
    malignant_safe          cancers flagged OR deferred: a doctor sees them
    malignant_auto_cleared  cancers given a benign answer automatically:
                            the DANGEROUS outcome (= 1 - malignant_safe)
    false_alarm_rate        benign lesions flagged as suspicious
    deferral_rate           share of all images sent to a doctor as "unsure"
    auto_rate / auto_acc    share answered automatically, and how often right
    """
    is_mal = np.isin(labels, MALIGNANT)
    pred = probs.argmax(1)
    susp, defer, auto = action == SUSPICIOUS, action == DEFER, action == AUTO
    safe = susp | defer
    out = {
        "n": int(len(labels)), "n_malignant": int(is_mal.sum()),
        "malignant_caught": float(susp[is_mal].mean()) if is_mal.any() else float("nan"),
        "malignant_safe": float(safe[is_mal].mean()) if is_mal.any() else float("nan"),
        "malignant_auto_cleared": float(auto[is_mal].mean()) if is_mal.any() else float("nan"),
        "false_alarm_rate": float(susp[~is_mal].mean()) if (~is_mal).any() else float("nan"),
        "suspicious_rate": float(susp.mean()),
        "deferral_rate": float(defer.mean()),
        "auto_rate": float(auto.mean()),
        "auto_acc": float((pred[auto] == labels[auto]).mean()) if auto.any() else float("nan"),
    }
    return out


def metrics_at_coverage_safe(probs, labels, coverage, kind="msp"):
    """evaluate.metrics_at_coverage plus a second malignant recall.

    The work division's version counts a DEFERRED cancer as missed (strict:
    'what the model catches by itself'). Clinically a deferred cancer goes to
    a doctor, so we also report 'malignant_safe' = caught OR deferred.
    """
    conf = confidence_score(probs, kind)
    m = ev.metrics_at_coverage(probs, labels, coverage, confidence=conf)
    n_keep = int(round(coverage * len(labels)))
    keep = np.zeros(len(labels), bool)
    keep[np.argsort(-conf, kind="stable")[:n_keep]] = True
    is_mal = np.isin(labels, MALIGNANT)
    pred_mal = np.isin(probs.argmax(1), MALIGNANT)
    m["malignant_safe"] = float(((~keep) | pred_mal)[is_mal].mean())
    return m


# ============================================== conformal prediction sets

def conformal_quantile(scores, alpha):
    """Split-conformal quantile with the finite-sample correction:
    the ceil((n+1)(1-alpha))/n empirical quantile (Angelopoulos & Bates, 2023)."""
    n = len(scores)
    level = math.ceil((n + 1) * (1 - alpha)) / n
    if level > 1:
        return float("inf")
    return float(np.quantile(scores, level, method="higher"))


def _never_empty(sets, probs):
    """An empty set gives no answer. Add the top class (keeps the guarantee,
    because it can only make sets bigger)."""
    empty = ~sets.any(axis=1)
    sets[empty, probs[empty].argmax(1)] = True
    return sets


def lac_threshold(cal_probs, cal_labels, alpha=0.10):
    """LAC / 'least ambiguous' sets (Sadinle et al., 2019). Score = 1 - p(true class).
    Returns qhat; a class c is in the set if 1 - p_c <= qhat, i.e. p_c >= 1 - qhat."""
    scores = 1 - cal_probs[np.arange(len(cal_labels)), cal_labels]
    return conformal_quantile(scores, alpha)


def lac_sets(probs, qhat):
    return _never_empty(probs >= 1 - qhat, probs)


def _aps_cumsum(probs):
    order = np.argsort(-probs, axis=1, kind="stable")
    srt = np.take_along_axis(probs, order, axis=1)
    return order, np.cumsum(srt, axis=1)


def aps_threshold(cal_probs, cal_labels, alpha=0.10):
    """APS, non-randomised (Romano et al., 2020). Score = total probability of
    all classes ranked at or above the true class."""
    order, cum = _aps_cumsum(cal_probs)
    rank_of_true = np.argmax(order == cal_labels[:, None], axis=1)
    scores = cum[np.arange(len(cal_labels)), rank_of_true]
    return conformal_quantile(scores, alpha)


def aps_sets(probs, qhat):
    order, cum = _aps_cumsum(probs)
    in_sorted = cum <= qhat
    sets = np.zeros_like(probs, dtype=bool)
    np.put_along_axis(sets, order, in_sorted, axis=1)
    return _never_empty(sets, probs)


def set_metrics(sets, labels):
    """Coverage (is the true class in the set?), set sizes, per-class coverage."""
    covered = sets[np.arange(len(labels)), labels]
    size = sets.sum(axis=1)
    per_class = [float(covered[labels == c].mean()) if (labels == c).any() else float("nan")
                 for c in range(NUM_CLASSES)]
    return {"coverage": float(covered.mean()), "mean_size": float(size.mean()),
            "singleton_rate": float((size == 1).mean()),
            "size_hist": np.bincount(size, minlength=NUM_CLASSES + 1)[1:].tolist(),
            "coverage_per_class": per_class}


# ====================================================== fast metrics

def _recalls(pred, y):
    r = np.full(NUM_CLASSES, np.nan)
    for c in range(NUM_CLASSES):
        m = y == c
        if m.any():
            r[c] = (pred[m] == c).mean()
    return r


def m_acc(p, y):
    return float((p.argmax(1) == y).mean())


def m_bal_acc(p, y):
    return float(np.nanmean(_recalls(p.argmax(1), y)))


def m_macro_f1(p, y):
    pred = p.argmax(1)
    f = []
    for c in range(NUM_CLASSES):
        tp = np.sum((pred == c) & (y == c))
        den = np.sum(pred == c) + np.sum(y == c)
        f.append(2 * tp / den if den else 0.0)
    return float(np.mean(f))


def m_recall_mel(p, y):
    return float(_recalls(p.argmax(1), y)[0])


def m_mal_recall(p, y):
    """Malignant recall at the argmax: a cancer called ANY malignant class counts."""
    is_mal = np.isin(y, MALIGNANT)
    return float(np.isin(p.argmax(1)[is_mal], MALIGNANT).mean()) if is_mal.any() else float("nan")


def m_mal_as_benign(p, y):
    return 1 - m_mal_recall(p, y)


def m_ece(p, y):
    return ev.expected_calibration_error(p, y)


def m_nll(p, y):
    return ev.nll(p, y)


def m_brier(p, y):
    return ev.brier_score(p, y)


def m_aurc(p, y):
    return aurc(p, y, "msp")


FAST_METRICS = {"acc": m_acc, "bal_acc": m_bal_acc, "macro_f1": m_macro_f1,
                "recall_mel": m_recall_mel, "mal_as_benign": m_mal_as_benign,
                "ece": m_ece, "nll": m_nll, "brier": m_brier, "aurc": m_aurc}
# metrics where LOWER is better (for reading the sign of a difference)
LOWER_IS_BETTER = {"mal_as_benign", "ece", "nll", "brier", "aurc"}


# ====================================================== bootstrap

def paired_bootstrap(labels, probs_a, probs_b, metrics=None, n_boot=1000, seed=0, ci=0.95):
    """Paired bootstrap of the difference B - A on the SAME resampled images.

    probs_a / probs_b: one (N, K) array, or a list of them (several seeds of
    one model: the metric is averaged over the seeds inside every resample, so
    the seed spread and the image sampling are both included).
    Resampling the same indices for both models is what makes it 'paired': the
    shared difficulty of the images cancels out, and the CI of the DIFFERENCE
    is much narrower than comparing two separate CIs (Efron & Tibshirani, 1993).

    Returns {metric: {"a", "b", "diff", "a_ci", "b_ci", "diff_ci", "p_le_0"}},
    where p_le_0 = share of resamples with diff <= 0 (a one-sided bootstrap
    p-value for 'B is larger').
    """
    metrics = metrics or FAST_METRICS
    A = probs_a if isinstance(probs_a, list) else [probs_a]
    B = probs_b if isinstance(probs_b, list) else [probs_b]
    y = np.asarray(labels)
    rng = np.random.default_rng(seed)
    idx_all = rng.integers(0, len(y), size=(n_boot, len(y)))
    lo, hi = (1 - ci) / 2 * 100, (1 + ci) / 2 * 100
    out = {}
    for name, fn in metrics.items():
        a0 = np.mean([fn(p, y) for p in A])
        b0 = np.mean([fn(p, y) for p in B])
        ab, bb = np.empty(n_boot), np.empty(n_boot)
        for i, idx in enumerate(idx_all):
            ab[i] = np.nanmean([fn(p[idx], y[idx]) for p in A])
            bb[i] = np.nanmean([fn(p[idx], y[idx]) for p in B])
        d = bb - ab
        out[name] = {"a": float(a0), "b": float(b0), "diff": float(b0 - a0),
                     "a_ci": np.nanpercentile(ab, [lo, hi]).tolist(),
                     "b_ci": np.nanpercentile(bb, [lo, hi]).tolist(),
                     "diff_ci": np.nanpercentile(d, [lo, hi]).tolist(),
                     "p_le_0": float(np.mean(d <= 0))}
    return out


def bootstrap_ci(labels, probs, fn, n_boot=1000, seed=0, ci=0.95):
    """CI of one metric of one model (list of seeds allowed)."""
    P = probs if isinstance(probs, list) else [probs]
    y = np.asarray(labels)
    rng = np.random.default_rng(seed)
    vals = np.array([np.nanmean([fn(p[idx], y[idx]) for p in P])
                     for idx in rng.integers(0, len(y), size=(n_boot, len(y)))])
    return [float(v) for v in np.nanpercentile(vals, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])]


# ================================================= difficult cases

def baseline_difficult(b0_probs_list, labels, margin=0.2):
    """Person 1's fixed rule (report §1.6): an image is baseline-difficult if
    B0 (softmax averaged over seeds 0-2) gets it wrong, or gives the true class
    a margin < `margin` over the best other class."""
    p = np.mean(b0_probs_list, axis=0)
    n = len(labels)
    true_p = p[np.arange(n), labels]
    other = p.copy()
    other[np.arange(n), labels] = -1
    return (p.argmax(1) != labels) | (true_p - other.max(1) < margin)


def top_uncertain(probs, frac=0.10, kind="msp"):
    """Mask of the `frac` least confident images."""
    c = confidence_score(probs, kind)
    k = int(round(frac * len(c)))
    mask = np.zeros(len(c), bool)
    mask[np.argsort(c, kind="stable")[:k]] = True
    return mask


# ================================================================ plots

def plot_reliability_pair(probs_before, probs_after, labels, title, out_path, n_bins=15):
    """Reliability diagram before vs after temperature scaling, side by side."""
    import os
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    edges = np.linspace(0, 1, n_bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    for ax, p, name in [(axes[0], probs_before, "before"), (axes[1], probs_after, "after")]:
        conf, correct = p.max(1), (p.argmax(1) == labels)
        accs, gaps = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            b = (conf > lo) & (conf <= hi)
            accs.append(correct[b].mean() if b.any() else 0)
            gaps.append(conf[b].mean() if b.any() else 0)
        counts = np.histogram(conf, edges)[0]
        ax.bar(centers, accs, width=1 / n_bins, edgecolor="black", alpha=0.8, label="accuracy in bin")
        ax.plot([0, 1], [0, 1], "--", color="gray", label="perfect calibration")
        for c, a, n in zip(centers, accs, counts):
            if n:
                ax.text(c, a + 0.01, str(n), ha="center", fontsize=6)
        ax.set_title(f"{name}: ECE {ev.expected_calibration_error(p, labels):.3f}, "
                     f"NLL {ev.nll(p, labels):.3f}", fontsize=9)
        ax.set_xlabel("confidence (max probability)")
        ax.legend(fontsize=7, loc="upper left")
    axes[0].set_ylabel("accuracy (numbers = images in bin)")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_risk_coverage_scores(curves, labels, out_path, title="Risk-coverage", kind="msp",
                              mark=(1.0, 0.9, 0.8)):
    """curves: {name: probs}. Same plot as evaluate.plot_risk_coverage, but
    takes probabilities (ensembles!) and any confidence score."""
    import os
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for name, p in curves.items():
        cov, risk, a = ev.risk_coverage(confidence_score(p, kind), p.argmax(1) == labels)
        ax.plot(cov, risk, label=f"{name} (AURC {a:.3f})")
    for m in mark:
        ax.axvline(m, color="gray", lw=0.6, ls=":")
    ax.set_xlabel("coverage (share of images the model answers)")
    ax.set_ylabel("risk (error rate on answered images)")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
