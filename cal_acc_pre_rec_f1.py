import numpy as np


def confusion_metrics(cm):
    """
    输入：
      cm: shape=(K, K) 的混淆矩阵，
          cm[i, j] 是预测为类 i，真实为类 j 的样本数
    返回：
      一个 dict，包含 per-class 的 TP, FP, FN, TN,
                  Precision, Recall, F1, Accuracy_per_class
                  以及 Overall Accuracy,
                  Macro-averaged Precision, Recall, F1, Accuracy
    """
    K = cm.shape[0]
    TP = np.diag(cm)
    FP = cm.sum(axis=1) - TP
    FN = cm.sum(axis=0) - TP
    TN = cm.sum() - (TP + FP + FN)
    total = TP + FP + FN + TN  # 每个类别的一对多总数

    # 计算各项指标
    precision = np.divide(TP, TP + FP, out=np.zeros_like(TP, dtype=float), where=(TP + FP) != 0)
    recall = np.divide(TP, TP + FN, out=np.zeros_like(TP, dtype=float), where=(TP + FN) != 0)
    f1 = np.divide(2 * precision * recall,
                   precision + recall,
                   out=np.zeros_like(TP, dtype=float),
                   where=(precision + recall) != 0)
    accuracy_per_class = np.divide(TP + TN, total, out=np.zeros_like(TP, dtype=float), where=total != 0)

    # Overall metrics
    overall_accuracy = TP.sum() / cm.sum()
    precision_macro = precision.mean()
    recall_macro = recall.mean()
    f1_macro = f1.mean()
    accuracy_macro = accuracy_per_class.mean()

    return {
        'TP': TP, 'FP': FP, 'FN': FN, 'TN': TN,
        'Precision': precision,
        'Recall': recall,
        'F1': f1,
        'Accuracy_per_class': accuracy_per_class,
        'Overall_Accuracy': overall_accuracy,
        'Precision_macro': precision_macro,
        'Recall_macro': recall_macro,
        'F1_macro': f1_macro,
        'Accuracy_macro': accuracy_macro,
    }


if __name__ == '__main__':
    # 你的 3×3 混淆矩阵（Predicted × True）
    # cm = np.array([
    #     [330, 4, 48],  # Pred=maotuan
    #     [2, 66, 22],  # Pred=maosi
    #     [60, 28, 0],  # Pred=background
    # ])
    cm = np.array([
        [346, 4, 31],  # Pred=maotuan
        [0, 75, 27],  # Pred=maosi
        [46, 19, 0],  # Pred=background
    ])
    labels = ['maotuan', 'maosi', 'background']

    m = confusion_metrics(cm)

    # 打印 Overall Accuracy
    print(f"Overall Accuracy: {m['Overall_Accuracy']:.4f}\n")

    # 打印每个类别的指标
    for i, lbl in enumerate(labels):
        print(f"Class `{lbl}`:")
        print(f"  TP = {m['TP'][i]}, FP = {m['FP'][i]}, FN = {m['FN'][i]}, TN = {m['TN'][i]}")
        print(f"  Precision = {m['Precision'][i]:.4f}")
        print(f"  Recall    = {m['Recall'][i]:.4f}")
        print(f"  F1-score  = {m['F1'][i]:.4f}")
        print(f"  Accuracy  = {m['Accuracy_per_class'][i]:.4f}\n")

    print("=== Macro-Averaged ===")
    print(f"Precision_macro = {m['Precision_macro']:.4f}")
    print(f"Recall_macro    = {m['Recall_macro']:.4f}")
    print(f"F1_macro        = {m['F1_macro']:.4f}")
    print(f"Accuracy_macro  = {m['Accuracy_macro']:.4f}")
