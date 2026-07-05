"""
Métricas de classificação (precision/recall/F1) via scikit-learn.

Sem dependência de Sacred: use cases e o tracking fino compartilham este helper.
`robust_accuracy` e `tasr` ficam como placeholders até a fase adversarial
(Issues #11/#12).
"""

from typing import Any, Dict, List

from sklearn.metrics import f1_score, precision_score, recall_score


def compute_sklearn_metrics(
    all_labels: List[int],
    all_preds: List[int],
) -> Dict[str, Any]:
    """
    Computa precision, recall e F1 via scikit-learn (média macro).

    robust_accuracy e tasr são None — placeholders para a etapa de
    ataques adversariais.

    Args:
        all_labels: Rótulos verdadeiros (índices de classe).
        all_preds:  Predições do modelo (índices de classe).

    Returns:
        Dicionário com precision, recall, f1, robust_accuracy, tasr.
    """
    avg = "macro"
    return {
        "precision": float(
            precision_score(all_labels, all_preds, average=avg, zero_division=0)
        ),
        "recall": float(
            recall_score(all_labels, all_preds, average=avg, zero_division=0)
        ),
        "f1": float(
            f1_score(all_labels, all_preds, average=avg, zero_division=0)
        ),
        # Placeholders — serão preenchidos quando attack_type != 'none'
        "robust_accuracy": None,
        "tasr": None,
    }
