
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

POS_LABEL = 1
SELECTION_METRIC = "f1"


def compute_metrics(y_true, y_pred, y_score) -> dict:

    y_true = np.asarray(y_true)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label=POS_LABEL, zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label=POS_LABEL, zero_division=0),
        "f1": f1_score(y_true, y_pred, pos_label=POS_LABEL, zero_division=0),
        "roc_auc": roc_auc_score(y_true == POS_LABEL, y_score),
        "pr_auc": average_precision_score(y_true, y_score, pos_label=POS_LABEL),
    }


def positive_proba(model, X):

    classes = list(model.classes_)
    return model.predict_proba(X)[:, classes.index(POS_LABEL)]
