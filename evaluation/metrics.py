from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix

LABELS = ["SUPPORTED", "CONTRADICTED", "INSUFFICIENT EVIDENCE"]

def calculate_metrics(y_true, y_pred):
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average="macro", zero_division=0
    )
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,
        "report": classification_report(y_true, y_pred, labels=LABELS, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist()
    }
