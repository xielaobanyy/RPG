import torch
import numpy as np
import cv2
from scipy.spatial.distance import directed_hausdorff
from scipy.spatial.distance import cdist
from medpy.metric.binary import hd95, asd as medpy_asd
from skimage.morphology import skeletonize, skeletonize_3d


def cl_score(v, s):
    """计算骨架体积重叠率 (Skeleton Volume Overlap)"""
    return np.sum(v * s) / (np.sum(s) + 1e-7)  # 加平滑项避免除零

def cldice(v_p, v_l):
    """
    计算 CLDice 指标（支持 2D/3D/4D 输入）
    
    Args:
        v_p (np.ndarray or torch.Tensor): 预测 mask (B x C x H x W) 或 (H x W)
        v_l (np.ndarray or torch.Tensor): 真实 mask (B x C x H x W) 或 (H x W)
    
    Returns:
        float: CLDice 分数
    """
    # 转换为 numpy array（如果是 PyTorch Tensor）
    if hasattr(v_p, 'cpu'):
        v_p = v_p.squeeze().cpu().numpy()  # 移除 batch 和 channel 维度
    if hasattr(v_l, 'cpu'):
        v_l = v_l.squeeze().cpu().numpy()
    
    # 确保是二值 mask（0/1 或 True/False）
    v_p = (v_p > 0.5).astype(np.uint8) if v_p.dtype != bool else v_p
    v_l = (v_l > 0.5).astype(np.uint8) if v_l.dtype != bool else v_l
    
    # 检查维度
    if v_p.shape != v_l.shape:
        raise ValueError("预测和真实 mask 形状不一致！")
    
    # 2D 情况（H x W）
    if len(v_p.shape) == 2:
        tprec = cl_score(v_p, skeletonize(v_l))
        tsens = cl_score(v_l, skeletonize(v_p))
    # 3D 情况（D x H x W）
    elif len(v_p.shape) == 3:
        tprec = cl_score(v_p, skeletonize_3d(v_l))
        tsens = cl_score(v_l, skeletonize_3d(v_p))
    # 4D 情况（B x C x H x W），只计算第一个样本
    elif len(v_p.shape) == 4:
        return cldice(v_p[0, 0], v_l[0, 0])  # 取第一个样本 + 第一个 channel
    else:
        raise ValueError("输入必须是 2D (H x W)、3D (D x H x W) 或 4D (B x C x H x W)！")
    
    return (2 * tprec * tsens) / (tprec + tsens + 1e-7)  # 加平滑项避免除零



def _threshold(x, threshold=None):
    if threshold is not None:
        return (x > threshold).type(x.dtype)
    else:
        return x


def _list_tensor(x, y):
    m = torch.nn.Sigmoid()
    if type(x) is list:
        x = torch.tensor(np.array(x))
        y = torch.tensor(np.array(y))
        if x.min() < 0:
            x = m(x)
    else:
        x, y = x, y
        if x.min() < 0:
            x = m(x)
    return x, y


def iou(pr, gt, eps=1e-7, threshold = 0.5):
    pr_, gt_ = _list_tensor(pr, gt)
    pr_ = _threshold(pr_, threshold=threshold)
    gt_ = _threshold(gt_, threshold=threshold)
    intersection = torch.sum(gt_ * pr_,dim=[1,2,3])
    union = torch.sum(gt_,dim=[1,2,3]) + torch.sum(pr_,dim=[1,2,3]) - intersection
    return ((intersection + eps) / (union + eps)).cpu().numpy()


def dice(pr, gt, eps=1e-7, threshold = 0.5):
    pr_, gt_ = _list_tensor(pr, gt)
    pr_ = _threshold(pr_, threshold=threshold)
    gt_ = _threshold(gt_, threshold=threshold)
    intersection = torch.sum(gt_ * pr_,dim=[1,2,3])
    union = torch.sum(gt_,dim=[1,2,3]) + torch.sum(pr_,dim=[1,2,3])
    return ((2. * intersection +eps) / (union + eps)).cpu().numpy()

# Average Surface Distance (ASD), averaged per mask in pixel/voxel units.
def asd(pred, gt):
    pr_, gt_ = _list_tensor(pred, gt)
    pred_bin = _threshold(pr_, threshold=0.5).detach().cpu().numpy().astype(bool)
    gt_bin = _threshold(gt_, threshold=0.5).detach().cpu().numpy().astype(bool)

    pred_bin = pred_bin.reshape(-1, pred_bin.shape[-2], pred_bin.shape[-1])
    gt_bin = gt_bin.reshape(-1, gt_bin.shape[-2], gt_bin.shape[-1])
    distances = []
    empty_distance = float(np.hypot(pred_bin.shape[-2], pred_bin.shape[-1]))
    for pred_mask, gt_mask in zip(pred_bin, gt_bin):
        pred_nonempty = np.any(pred_mask)
        gt_nonempty = np.any(gt_mask)
        if not pred_nonempty and not gt_nonempty:
            distances.append(0.0)
        elif not pred_nonempty or not gt_nonempty:
            distances.append(empty_distance)
        else:
            distances.append(float(medpy_asd(pred_mask, gt_mask)))
    return float(np.mean(distances))


# 95th Percentile Hausdorff Distance (HD95) using PyTorch
def hd95_(pr, gt):
    pr_, gt_ = _list_tensor(pr, gt)
    pred_bin = _threshold(pr_, threshold=0.5).detach().cpu().numpy().astype(bool)
    gt_bin = _threshold(gt_, threshold=0.5).detach().cpu().numpy().astype(bool)

    pred_bin = pred_bin.reshape(-1, pred_bin.shape[-2], pred_bin.shape[-1])
    gt_bin = gt_bin.reshape(-1, gt_bin.shape[-2], gt_bin.shape[-1])
    distances = []
    empty_distance = float(np.hypot(pred_bin.shape[-2], pred_bin.shape[-1]))
    for pred_mask, gt_mask in zip(pred_bin, gt_bin):
        pred_nonempty = np.any(pred_mask)
        gt_nonempty = np.any(gt_mask)
        if not pred_nonempty and not gt_nonempty:
            distances.append(0.0)
        elif not pred_nonempty or not gt_nonempty:
            distances.append(empty_distance)
        else:
            distances.append(float(hd95(pred_mask, gt_mask)))
    return float(np.mean(distances))



def SegMetrics(pred, label, metrics):
    metric_list = []  
    if isinstance(metrics, str):
        metrics = [metrics, ]
    for i, metric in enumerate(metrics):
        if not isinstance(metric, str):
            continue
        elif metric == 'iou':
            metric_list.append(np.mean(iou(pred, label)))
        elif metric == 'dice':
            metric_list.append(np.mean(dice(pred, label)))
        elif metric == 'cdice':
            metric_list.append(np.mean(cldice(pred, label)))
        elif metric == 'asd':
            metric_list.append(np.mean(asd(pred, label)))
        elif metric == 'hd95':
            metric_list.append(np.mean(hd95_(pred, label)))
        else:
            raise ValueError('metric %s not recognized' % metric)
    if pred is not None:
        metric = np.array(metric_list)
    else:
        raise ValueError('metric mistakes in calculations')
    return metric
