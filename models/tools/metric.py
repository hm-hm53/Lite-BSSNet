import numpy as np
import torch
from skimage.segmentation import find_boundaries
from skimage.morphology import binary_dilation, disk
from skimage.morphology import skeletonize

import numpy as np



def bfscore_binary_skimage(pred, gt, tolerance=2):
    # pred, gt: (H,W) bool/0-1
    bp = find_boundaries(pred, mode="outer")
    bg = find_boundaries(gt, mode="outer")

    if tolerance > 0:
        se = disk(tolerance)
        bg_d = binary_dilation(bg, se)
        bp_d = binary_dilation(bp, se)
    else:
        bg_d, bp_d = bg, bp

    tp_p = np.logical_and(bp, bg_d).sum()  # pred boundary near gt
    tp_r = np.logical_and(bg, bp_d).sum()  # gt boundary near pred
    n_p = bp.sum()
    n_g = bg.sum()

    precision = tp_p / (n_p + 1e-12)
    recall = tp_r / (n_g + 1e-12)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    return precision, recall, f1


def bfscore_multiclass_skimage(pred, gt, num_classes, tolerance=2, ignore_index=None, average="macro"):
    valid = np.ones_like(gt, dtype=bool)
    if ignore_index is not None:
        valid &= (gt != ignore_index)

    f1s, weights = [], []
    for c in range(num_classes):
        p = ((pred == c) & valid)
        g = ((gt == c) & valid)
        _, _, f1 = bfscore_binary_skimage(p, g, tolerance=tolerance)
        f1s.append(f1)

        # weight by GT boundary count
        bg = find_boundaries(g, mode="outer")
        weights.append(bg.sum())

    f1s = np.asarray(f1s, float)
    weights = np.asarray(weights, float)

    if average == "macro":
        return float(f1s.mean()), f1s
    elif average == "weighted":
        denom = weights.sum()
        return float((f1s * weights).sum() / denom) if denom > 0 else float(f1s.mean()), f1s
    else:
        raise ValueError("average must be 'macro' or 'weighted'")
def cldice_binary_skimage(pred, gt):
    """
    pred, gt: (H,W) bool/0-1 arrays
    Returns: tprec, trec, cldice
    """
    pred = pred.astype(bool)
    gt = gt.astype(bool)

    # Skeletons
    sp = skeletonize(pred)  # skeleton of prediction
    sg = skeletonize(gt)    # skeleton of GT

    sp_sum = sp.sum()
    sg_sum = sg.sum()

    # tprec = |S(P) ∩ G| / |S(P)|
    tprec = (np.logical_and(sp, gt).sum() / (sp_sum + 1e-12)) if sp_sum > 0 else 0.0
    # trec = |S(G) ∩ P| / |S(G)|
    trec = (np.logical_and(sg, pred).sum() / (sg_sum + 1e-12)) if sg_sum > 0 else 0.0

    cldice = (2.0 * tprec * trec) / (tprec + trec + 1e-12)
    return float(tprec), float(trec), float(cldice)


def cldice_multiclass_skimage(pred, gt, num_classes, ignore_index=None, average="macro"):
    """
    pred, gt: (H,W) int arrays
    Returns:
      cldice_avg: float
      cldice_per: (C,) float array
      tprec_per: (C,) float array
      trec_per: (C,) float array
    """
    valid = np.ones_like(gt, dtype=bool)
    if ignore_index is not None:
        valid &= (gt != ignore_index)

    cldice_list, tprec_list, trec_list = [], [], []
    weights = []

    for c in range(num_classes):
        p = ((pred == c) & valid)
        g = ((gt == c) & valid)

        tprec, trec, cd = cldice_binary_skimage(p, g)
        tprec_list.append(tprec)
        trec_list.append(trec)
        cldice_list.append(cd)


        sg = skeletonize(g.astype(bool))
        weights.append(sg.sum())

    cldice_per = np.asarray(cldice_list, dtype=float)
    tprec_per = np.asarray(tprec_list, dtype=float)
    trec_per = np.asarray(trec_list, dtype=float)
    weights = np.asarray(weights, dtype=float)

    if average == "macro":
        cldice_avg = float(cldice_per.mean())
    elif average == "weighted":
        denom = weights.sum()
        cldice_avg = float((cldice_per * weights).sum() / denom) if denom > 0 else float(cldice_per.mean())
    else:
        raise ValueError("average must be 'macro' or 'weighted'")

    return cldice_avg, cldice_per, tprec_per, trec_per


class Evaluator(object):
    def __init__(self, num_class):
        self.num_class = num_class
        self.confusion_matrix = np.zeros((self.num_class,) * 2)
        self.eps = 1e-8

    def get_tp_fp_tn_fn(self):
        tp = np.diag(self.confusion_matrix)
        fp = self.confusion_matrix.sum(axis=0) - np.diag(self.confusion_matrix)
        fn = self.confusion_matrix.sum(axis=1) - np.diag(self.confusion_matrix)
        tn = np.diag(self.confusion_matrix).sum() - np.diag(self.confusion_matrix)
        return tp, fp, tn, fn

    def Precision(self):
        tp, fp, tn, fn = self.get_tp_fp_tn_fn()
        precision = tp / (tp + fp + self.eps)
        return precision

    def Recall(self):
        tp, fp, tn, fn = self.get_tp_fp_tn_fn()
        recall = tp / (tp + fn + self.eps)
        return recall

    def F1(self):
        tp, fp, tn, fn = self.get_tp_fp_tn_fn()
        Precision = tp / (tp + fp + self.eps)
        Recall = tp / (tp + fn + self.eps)
        F1 = (2.0 * Precision * Recall) / (Precision + Recall + self.eps)
        return F1

    def OA(self):
        OA = np.diag(self.confusion_matrix).sum() / (self.confusion_matrix.sum() + self.eps)
        return OA

    def Intersection_over_Union(self):
        tp, fp, tn, fn = self.get_tp_fp_tn_fn()
        IoU = tp / (tp + fn + fp + self.eps)
        return IoU

    def Dice(self):
        tp, fp, tn, fn = self.get_tp_fp_tn_fn()
        Dice = 2 * tp / ((tp + fp) + (tp + fn) + self.eps)
        return Dice

    def Pixel_Accuracy_Class(self):
        Acc = np.diag(self.confusion_matrix) / (self.confusion_matrix.sum(axis=0) + self.eps)
        return Acc

    def Frequency_Weighted_Intersection_over_Union(self):
        freq = np.sum(self.confusion_matrix, axis=1) / (np.sum(self.confusion_matrix) + self.eps)
        iou = self.Intersection_over_Union()
        FWIoU = (freq[freq > 0] * iou[freq > 0]).sum()
        return FWIoU

    def _generate_matrix(self, gt_image, pre_image):
        mask = (gt_image >= 0) & (gt_image < self.num_class)
        label = self.num_class * gt_image[mask].astype('int') + pre_image[mask]
        count = np.bincount(label, minlength=self.num_class ** 2)
        confusion_matrix = count.reshape(self.num_class, self.num_class)
        return confusion_matrix

    def add_batch(self, gt_image, pre_image):
        assert gt_image.shape == pre_image.shape, 'pre_image shape {}, gt_image shape {}'.format(pre_image.shape,
                                                                                                 gt_image.shape)
        self.confusion_matrix += self._generate_matrix(gt_image, pre_image)

    def reset(self):
        self.confusion_matrix = np.zeros((self.num_class,) * 2)


    def BFScore(self, gt, pred, tolerance=2, ignore_index=None, average="macro"):
        return bfscore_multiclass_skimage(pred, gt, self.num_class, tolerance, ignore_index, average)


    def clDice(self, gt, pred, ignore_index=None, average="macro"):
        """
        gt, pred: (H,W) int arrays
        return: cldice_avg, cldice_per, tprec_per, trec_per
        """
        return cldice_multiclass_skimage(pred, gt, self.num_class, ignore_index=ignore_index, average=average)


if __name__ == '__main__':

    gt = np.array([[0, 2, 1],
                   [1, 2, 1],
                   [1, 0, 1]])

    pre = np.array([[0, 1, 1],
                    [2, 0, 1],
                    [1, 1, 1]])

    eval = Evaluator(num_class=3)
    eval.add_batch(gt, pre)
    print("confusion:\n", eval.confusion_matrix)
    print("IoU:", eval.Intersection_over_Union())
    print("OA:", eval.OA())
    print("F1:", eval.F1())

    bf_avg, bf_per = eval.BFScore(gt, pre, tolerance=1, average="macro")
    print("BFScore macro:", bf_avg)
    print("BFScore per-class:", bf_per)
    cd_avg, cd_per, tprec_per, trec_per = eval.clDice(gt, pre, average="macro")
    print("clDice macro:", cd_avg)
    print("clDice per-class:", cd_per)
    print("tprec per-class:", tprec_per)
    print("trec per-class:", trec_per)
