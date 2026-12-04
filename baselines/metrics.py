from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    completeness_score,
    homogeneity_score,
    v_measure_score
)


def ari(gt_labels, pred_labels):
    return adjusted_rand_score(gt_labels, pred_labels)

def ami(gt_labels, pred_labels):
    return adjusted_mutual_info_score(gt_labels, pred_labels)

def homg_score(gt_labels, pred_labels):
    return homogeneity_score(gt_labels, pred_labels)

def cmplts_score(gt_labels, pred_labels):
    return completeness_score(gt_labels, pred_labels)

def v_mesure(gt_labels, pred_labels):
    return v_measure_score(gt_labels, pred_labels)
