"""Shared statistics for the secondary analyses. Same models, folds and test as evaluate.py."""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import cohen_kappa_score, f1_score
from evaluate import models, out_of_fold

PILOT = ["00", "01", "02"]


def columns(df, *prefixes):
    return [c for c in df if c.split("__")[0] in prefixes]


def predict(df, cols, model="logreg"):
    """Out-of-fold predictions; folds are grouped by person."""
    return out_of_fold(df[cols].to_numpy(), df.stage.to_numpy(), df.subject.to_numpy(), models()[model])


def kappa_by_person(df, pred):
    return pd.Series({s: cohen_kappa_score(df.stage.to_numpy()[i], pred[i])
                      for s, i in df.groupby("subject").indices.items()})


def stage_f1_by_person(df, pred, stage):
    """One-vs-rest F1, for people who have that stage."""
    y = df.stage.to_numpy()
    return pd.Series({s: f1_score(y[i] == stage, pred[i] == stage, zero_division=0)
                      for s, i in df.groupby("subject").indices.items() if (y[i] == stage).any()})


def compare(hi, lo):
    """Paired difference over people: mean, 95% bootstrap interval, two-sided Wilcoxon."""
    d = (hi - lo).to_numpy(); n = len(d)
    b = np.random.default_rng(0).choice(d, (10000, n)).mean(axis=1)
    return dict(n_subjects=n, mean_diff=d.mean(), ci_low=np.percentile(b, 2.5), ci_high=np.percentile(b, 97.5),
                p=wilcoxon(d).pvalue, subjects_improved=int((d > 0).sum()))


def holm(p):
    """Holm-adjusted p-values."""
    p = np.asarray(p, float); order = np.argsort(p); m = len(p)
    adj = np.maximum.accumulate(p[order] * (m - np.arange(m)))
    out = np.empty(m); out[order] = np.minimum(adj, 1)
    return out
