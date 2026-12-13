import torch
import numpy as np
import sys
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

def mAP(
    predictions,
    ground_truths,
    grid_size,
    num_classes,
    iou_threshold
):

    ap_values = []
    for class_idx in range(num_classes):
        ap_score = ap(
            grid_size,
            predictions,
            ground_truths,
            class_idx,
            iou_threshold
        )

        if not np.isnan(ap_score):
            ap_values.append(ap_score)
    
    if len(ap_values) == 0:
        return np.nan
    
    return float(np.mean(ap_values))


def ap(
    grid_size,
    predictions,
    ground_truths,
    class_idx,
    iou_threshold
):
    
    """
    Calculate Average Precision (AP) for a specific class.

    Args:
        predictions (list[dict]): NMS-filtered predicted detections.
            Each dictionary contains:
                - filename (str): Name of the image file.
                - box (list): Predicted bounding box in the format
                [row, col, x, y, w, h].
                - score (float): Detection confidence score multiplied
                by the predicted class probability.
                - cls (int): Predicted class ID.

        ground_truths (list[dict]): Ground-truth bounding boxes.
            Each dictionary contains:
                - filename (str): Name of the image file.
                - box (list): Ground-truth bounding box in the format
                [row, col, x, y, w, h].
                - cls (int): Ground-truth class ID.

    Returns:
        float: Average Precision (AP) for the specified class.
        Returns NaN if no ground-truth objects exist for the class,
        or 0.0 if ground-truth objects exist but no predictions
        are available for the class.
    """

    gt_by_filename = {}

    # Group ground-truth boxes by filename for the specified class
    for gt in ground_truths:
        if gt['cls'] != class_idx:
            continue
        
        gt_by_filename.setdefault(gt['filename'], []).append(gt['box'])
        
    
    num_gt = sum(len(boxes) for boxes in gt_by_filename.values())

    # Return NaN if there are no ground-truth boxes for this class
    if num_gt == 0:
        return np.nan
    
    # Select predictions belonging to the specified class
    # and sort them by confidence score in descending order
    preds_by_score = []

    for pred in predictions:
        if pred['cls'] == class_idx:
            preds_by_score.append(pred)
    
    preds_by_score.sort(key = lambda pred: pred['score'], reverse = True)

    if len(preds_by_score) == 0:
        return 0.0

    # Initialize true-positive (TP) and false-positive (FP) arrays
    # for predictions sorted by confidence score
    tp = torch.zeros(len(preds_by_score))
    fp = torch.zeros(len(preds_by_score))

    # Track whether each ground-truth box has already been matched
    matched = {
        filename: np.zeros(len(boxes), dtype = bool) 
         for filename, boxes in gt_by_filename.items()
    }

    for i in range(len(preds_by_score)):
        pred = preds_by_score[i] 
        filename = pred['filename']

        # If the image has no ground-truth boxes for this class,
        # classify the prediction as a false positive
        if filename not in gt_by_filename:
            fp[i] = 1
            continue

        # unmatched_indices = np.where(~matched[filename])[0]

        # if len(unmatched_indices) == 0:
        #     fp[i] = 1
        #     continue
        

        pred_box = torch.as_tensor(
            pred['box'],
            dtype = torch.float32
        )

        gt_boxes = torch.as_tensor(
             gt_by_filename[filename],
             dtype = torch.float32
        )

        # gt_boxes = torch.as_tensor(
        #     gt_by_filename[filename],
        #     dtype = torch.float32
        # )[unmatched_indices]

         # Calculate IoU between the prediction and all ground-truth boxes
        # Select the ground-truth box with the highest IoU
        iou_scores = iou(grid_size, pred_box, gt_boxes)
        idx = int(iou_scores.argmax().item())
        
        # If the highest IoU is below the threshold, classify as FP
        if iou_scores[idx].item() < iou_threshold:
            fp[i] = 1
        elif not matched[filename][idx]:
            matched[filename][idx] = True
            tp[i] = 1
        # If the best-matching ground-truth box has already been matched,
        # classify the prediction as FP (duplicate detection)
        else:
            fp[i] = 1

        # if iou_scores[idx].item() >= iou_threshold:
        #     matched[filename][unmatched_indices[idx]] = True
        #     tp[i] = 1
        # else:
        #     fp[i] = 1

    # Calculate recall and precision at each prediction
    tp_cumsum = torch.cumsum(tp, dim = 0)
    fp_cumsum = torch.cumsum(fp, dim = 0)

    recall = tp_cumsum / num_gt
    precision = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-8)

    # Add boundary values to the recall and precision curves
    mrec = torch.cat([
        torch.tensor([0.0]), recall, torch.tensor([1.0])
    ])

    mpre = torch.cat([
        torch.tensor([0.0]), precision, torch.tensor([0.0])
    ])

    # Construct the precision envelope by propagating
    # the maximum precision value from right to left
    for i in range(len(mrec) - 2, -1, -1):
        mpre[i] = torch.maximum(mpre[i], mpre[i + 1])
    
    # Find indices where recall changes
    indices = torch.where(mrec[1:] != mrec[:-1])[0]

    ap = torch.sum((mrec[indices + 1] - mrec[indices]) * mpre[indices + 1])

    return ap.item()

def NMS(
    config,
    prediction
):

    """
    Apply non-maximum suppression (NMS) to a single image.

    Args:
        prediction (Tensor):
            Shape: [grid_size, grid_size, num_boxes * 5 + num_classes].

    Returns:
        list: NMS detections in the format
            [row, col, x, y, w, h, box_idx, score, class_idx].

        score: Confidence score multiplied by class probability.
    """

    grid_size = config.GRID_SIZE 
    score_threshold = config.SCORE_THRESHOLD 
    nms_iou_threshold = config.NMS_IOU_THRESHOLD 
    num_boxes = config.NUM_BOXES 
    num_classes = config.NUM_CLASSES 

    with torch.no_grad():
        # Filter detections by score for each class
        filtered_detections = [[] for _ in range(num_classes)]

        for row in range(grid_size):
            for col in range(grid_size):
                class_probs = prediction[row, col, num_boxes * 5:]
                class_idx = class_probs.argmax().item()
                class_prob = class_probs[class_idx].item()

                for box_idx in range(num_boxes):
                    start = box_idx * 5
                    x, y, w, h, confidence = prediction[
                        row, col, start: start + 5
                    ].tolist()
                    
                    score = confidence * class_prob

                    if score > score_threshold:
                        filtered_detections[class_idx].append([
                            row, 
                            col,
                            x,
                            y,
                            w,
                            h,
                            box_idx,
                            score,
                            class_idx,
                        ])

        # Apply NMS independently to each class
        keep = []

        for detections in filtered_detections:
            detections.sort(key = lambda x : x[7], reverse=True)

            while detections:
                best_detection = detections.pop(0)
                keep.append(best_detection)

                row, col, x, y, w, h = best_detection[:6]
                remaining = []

                pred_box = torch.tensor([row, col, x, y, w, h])

                for detection in detections:
                    cmp_row, cmp_col, cmp_x, cmp_y, cmp_w, cmp_h = (
                        detection[:6]
                    )

                    tgt_box = torch.tensor([
                        cmp_row, cmp_col, cmp_x, cmp_y, cmp_w, cmp_h
                    ])

                    iou_score = iou(
                        grid_size,
                        pred_box,
                        tgt_box,
                    )

                    if iou_score.item() <= nms_iou_threshold:
                        remaining.append(detection)

                detections = remaining

        return keep

def get_predictors(targets, predictions, grid_size, num_boxes):
    
    """
    Returns the best predictor index for each grid cell in a batch.

    Args:
        targets (Tensor): Ground-truth bounding boxes.
            Shape: [batch_size, grid_size, grid_size, 6].
                Each cell contains [x, y, w, h, class_id, objectness].

        predictions (Tensor): Predicted bounding boxes.
            Shape: [batch_size, grid_size, grid_size, num_boxes * 5 + num_classes].
                Each box contains [x, y, w, h, confidence],
                followed by class scores.

    Returns:
        Tensor: Shape [batch_size, grid_size, grid_size].
            Each element contains the index of the predictor with the highest IoU
            for the corresponding occupied cell. Empty cells are assigned -1.
    """

    with torch.no_grad():
        batch_size = targets.size(0)
        batch_predictors = []

        pred_boxes = predictions[..., : num_boxes * 5].reshape(
            batch_size, 
            grid_size,
            grid_size,
            num_boxes,
            5,
        )[..., :4]

        target_boxes = targets[..., :4]

        for batch_idx in range(batch_size):
            img_predictor = torch.full(
                (grid_size, grid_size),
                -1,
                dtype=torch.long,
                device=targets.device
            )   

            for row in range(grid_size):
                for col in range(grid_size):
                    if targets[batch_idx, row, col, 5] == 0:
                        continue

                    # Add row and col to match iou()'s input format.
                    pred_xywh = pred_boxes[batch_idx, row, col]
                    target_xywh = target_boxes[batch_idx, row, col]

                    pred_box = torch.cat([
                        torch.tensor(
                            [row, col],
                            dtype = pred_xywh.dtype,
                            device = pred_xywh.device,
                        ).expand(num_boxes, 2),
                        pred_xywh
                    ], dim = -1)

                    target_box = torch.cat([
                        torch.tensor(
                            [row, col],
                            dtype = target_xywh.dtype,
                            device = target_xywh.device,
                        ),
                        target_xywh
                    ], dim = -1)

                    iou_score = iou(
                        grid_size,
                        pred_box,
                        target_box
                    )

                    img_predictor[row, col] = iou_score.argmax(dim = 0)

            batch_predictors.append(img_predictor)

        return torch.stack(batch_predictors)

def iou(grid_size, pred_box, target_box):

    """
    Calculate IoU between predicted and target bounding boxes.

    Args:
        pred_box: [BATCH, S, S, B, 4], [x, y, w, h]
        target_box: [BATCH, S, S, 4], [x, y, w, h]

        x, y: cell-relative coordinates.
        w, h: image-relative coordinates.

    Returns:
        IoU Tensor: [BATCH, S, S, B]
    """

    with torch.no_grad():
        pred_x, pred_y, pred_w, pred_h = pred_box.unbind(dim=-1)
        tgt_x, tgt_y, tgt_w, tgt_h = target_box.unbind(dim=-1)

        pred_xy = torch.stack((pred_x, pred_y), dim=-1)
        tgt_xy = torch.stack((tgt_x, tgt_y), dim=-1)
        pred_wh = torch.stack((pred_w, pred_h), dim=-1)
        tgt_wh = torch.stack((tgt_w, tgt_h), dim=-1)

        pred_wh = pred_wh * grid_size
        tgt_wh = tgt_wh * grid_size

        # Convert center coordinates to corner coordinates.
        pred_min = pred_xy - pred_wh / 2
        pred_max = pred_xy + pred_wh / 2
        tgt_min = tgt_xy - tgt_wh / 2
        tgt_max = tgt_xy + tgt_wh / 2

        # Calculate the intersection area.
        inter_wh = (torch.minimum(pred_max, tgt_max) - 
                        torch.maximum(pred_min, tgt_min)).clamp(min=0)
        intersection = inter_wh[..., 0] * inter_wh[..., 1]

        # Calculate the union area.
        pred_area = pred_wh[..., 0] * pred_wh[..., 1]
        tgt_area = tgt_wh[..., 0] * tgt_wh[..., 1]
        union = (pred_area + tgt_area - intersection).clamp(min = 1e-6)
    
        return intersection / union

def yolo_loss(
    targets, 
    predictions,
    grid_size, 
    num_boxes, 
):
    lambda_coord = 5
    lambda_noobj = 0.5

    batch_size = targets.shape[0]

    # obj mask
    obj_mask = targets[..., 4] > 0
    
    tgt_boxes = targets[ ..., :4]

    pred_boxes = predictions[..., :num_boxes * 5].reshape(
            batch_size, grid_size, grid_size, num_boxes, 5
        )
    pred_boxes_coord = pred_boxes[..., :4]

    tgt_conf = iou(grid_size, pred_boxes_coord, tgt_boxes.unsqueeze(-2)).detach()
    best_iou, best_pred_boxes_idx = torch.max(tgt_conf, dim=-1)

    best_idx = best_pred_boxes_idx.unsqueeze(-1).unsqueeze(-1)
    best_idx = best_idx.expand(-1, -1, -1, 1, 5)
    responsible_boxes = torch.gather(pred_boxes, dim=-2, index=best_idx).squeeze(-2)

    #Calculate loss
    loss_xy = F.mse_loss(
        responsible_boxes[..., :2][obj_mask],
        tgt_boxes[..., :2][obj_mask],
        reduction='sum')

    loss_wh = F.mse_loss(
        torch.sqrt(responsible_boxes[..., 2:4][obj_mask].clamp(min=1e-6)),
        torch.sqrt(tgt_boxes[..., 2:4][obj_mask].clamp(min=1e-6)),
        reduction='sum'
    )

    loss_obj_conf = F.mse_loss(
        responsible_boxes[..., 4][obj_mask],
        best_iou[obj_mask],
        reduction='sum'
    )

    # noobj mask
    noobj_mask = torch.ones_like(pred_boxes[..., 4], dtype=torch.bool)
    noobj_mask.scatter_(
        dim=-1, 
        index=best_pred_boxes_idx.unsqueeze(-1),
        src=(~obj_mask).unsqueeze(-1)
    )

    loss_noobj_conf = torch.sum(
        pred_boxes[..., 4][noobj_mask] ** 2
    )

    loss_class =  F.mse_loss(
        predictions[..., num_boxes * 5:][obj_mask],
        targets[..., 5:][obj_mask],
        reduction='sum'
    )
    
    loss = (
        lambda_coord * (loss_xy + loss_wh)
        + loss_obj_conf
        + lambda_noobj * loss_noobj_conf
        + loss_class
    )

    return loss / batch_size