import torch
import numpy as np
import sys
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from utils import convert_boxes

def NMS(
    prediction,
    filename,
    grid_size,
    num_boxes,
    num_classes,
    nms_score_threshold,
    nms_iou_threshold,
):
    """
    Apply class-wise non-maximum suppression (NMS) to a single image.

    Args:
        prediction (Tensor): Model prediction with shape
            [S, S, B * 5 + C].
        filename (str): Filename of the input image.
        grid_size (int): Grid size (S).
        num_boxes (int): Number of bounding box predictors (B).
        num_classes (int): Number of object classes (C).
        nms_score_threshold (float): Minimum detection score threshold.
        nms_iou_threshold (float): IoU threshold for suppressing
            overlapping bounding boxes.

    Returns:
        list[dict]: Detections remaining after NMS. Each dictionary contains:
            filename (str): Input image filename.
            box (list[float]): Bounding box in normalized image coordinates
                [x, y, w, h].
            conf (float): Predicted objectness confidence.
            score (float): Detection score (objectness * class probability).
            class_id (int): Predicted class index.

    Notes:
        - NMS is performed independently for each class.
        - Detections are processed in descending order of detection score.
    """

    with torch.no_grad():
        bboxes = convert_boxes(
                                prediction, 
                                grid_size, 
                                num_boxes, 
                                num_classes
                            )
        class_probs = bboxes[..., 5:]
        class_prob, class_indices = torch.max(class_probs, dim=-1)
        confidences = bboxes[..., 4]

        scores = confidences * class_prob
        bboxes = torch.cat([
            bboxes[..., :5],
            scores.unsqueeze(-1),
            class_indices.unsqueeze(-1),
        ], dim=-1)

        score_mask = bboxes[..., 5] > nms_score_threshold
        filtered_bboxes = bboxes[score_mask]

        # Filter detections by score for each class
        filtered_detections = [
            filtered_bboxes[filtered_bboxes[..., -1] == idx] 
            for idx in range(num_classes)
        ]
        # Detection format: [x, y, w, h, objectness, score, class_id]

        # Apply NMS independently to each class
        keep = []

        for detections in filtered_detections:

            if detections.shape[0] == 0:
                continue

            sorted_indices = torch.argsort(
                detections[..., 5],
                descending=True
            )
            sorted_detections = detections[sorted_indices]
            
            while sorted_detections.shape[0] > 0:
                best_detection = sorted_detections[0]
                keep.append(best_detection)

                remaining = sorted_detections[1:]

                if remaining.shape[0] == 0:
                    break

                iou_scores = iou(
                    grid_size,
                    best_detection[:4],
                    remaining[..., :4],
                    result_type='image'
                )

                sorted_detections = remaining[iou_scores <= nms_iou_threshold]

        # Convert detections to a list of dictionaries
        results = []

        for detection in keep:

            results.append({
                'filename': filename,
                'box': detection[:4].tolist(),
                'conf': detection[4].item(),
                'score': detection[5].item(),
                'class_id': int(detection[6].item()),
            })

        return results


def iou(grid_size, pred_box, target_box, result_type='image'):
    """
    Calculate the Intersection over Union (IoU) between bounding boxes.

    Args:
        grid_size (int): Grid size (S).
        pred_box (Tensor): Predicted bounding boxes with shape
            [..., 4].
        target_box (Tensor): Target bounding boxes with shape
            [..., 4].
        result_type (str): Coordinate system used for IoU calculation.
            'image': Use normalized image-space coordinates.
            'grid': Scale coordinates to grid-space coordinates.

    Returns:
        Tensor: IoU values between predicted and target bounding boxes.
            Shape: [...] (broadcasted shape of the input boxes).

    Notes:
        - Bounding boxes use the [x, y, w, h] format.
        - x and y represent center coordinates, while w and h represent
          bounding box width and height.
        - Converts center coordinates to corner coordinates to calculate
          intersection and union areas.
    """

    with torch.no_grad():
        pred_x, pred_y, pred_w, pred_h = pred_box.unbind(dim=-1)
        tgt_x, tgt_y, tgt_w, tgt_h = target_box.unbind(dim=-1)

        pred_xy = torch.stack((pred_x, pred_y), dim=-1)
        tgt_xy = torch.stack((tgt_x, tgt_y), dim=-1)
        pred_wh = torch.stack((pred_w, pred_h), dim=-1)
        tgt_wh = torch.stack((tgt_w, tgt_h), dim=-1)

        if result_type == 'grid':
            pred_xy = pred_xy * grid_size
            tgt_xy = tgt_xy * grid_size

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
    """
    Calculate the YOLO v1 loss for a batch of images.

    Args:
        targets (Tensor): Ground-truth labels with shape
            [N, S, S, 5 + C].
        predictions (Tensor): Model predictions with shape
            [N, S, S, B * 5 + C].
        grid_size (int): Grid size (S).
        num_boxes (int): Number of bounding box predictors per grid cell (B).

    Returns:
        Tensor: Batch-normalized YOLO v1 loss.

    Notes:
        - Selects the responsible bounding box predictor based on the
          highest IoU with the ground-truth box.
        - Computes coordinate, object confidence, no-object confidence,
          and classification losses.
        - Applies lambda_coord and lambda_noobj to balance the loss terms.
    """

    lambda_coord = 5
    lambda_noobj = 0.5

    batch_size = targets.shape[0]

    
    # Identify grid cells containing objects
    obj_mask = targets[..., 4] > 0
    tgt_boxes = targets[ ..., :4]

    # Reshape predictions into individual bounding box predictors
    pred_boxes = predictions[..., :num_boxes * 5].reshape(
            batch_size, grid_size, grid_size, num_boxes, 5
        )
    pred_boxes_coord = pred_boxes[..., :4]

    # Select the responsible predictor based on the highest IoU
    tgt_conf = iou(
        grid_size, 
        pred_boxes_coord, 
        tgt_boxes.unsqueeze(-2), 
        result_type='grid'
    ).detach()
    best_iou, best_pred_boxes_idx = torch.max(tgt_conf, dim=-1)

    best_idx = best_pred_boxes_idx.unsqueeze(-1).unsqueeze(-1)
    best_idx = best_idx.expand(-1, -1, -1, 1, 5)
    responsible_boxes = torch.gather(pred_boxes, dim=-2, index=best_idx).squeeze(-2)

    # Calculate coordinate and confidence losses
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

    # Calculate no-object confidence loss
    noobj_mask = torch.ones_like(pred_boxes[..., 4], dtype=torch.bool)
    noobj_mask.scatter_(
        dim=-1, 
        index=best_pred_boxes_idx.unsqueeze(-1),
        src=(~obj_mask).unsqueeze(-1)
    )

    loss_noobj_conf = torch.sum(
        pred_boxes[..., 4][noobj_mask] ** 2
    )

    # Calculate classification loss
    loss_class =  F.mse_loss(
        predictions[..., num_boxes * 5:][obj_mask],
        targets[..., 5:][obj_mask],
        reduction='sum'
    )
    
    # Combine loss terms and normalize by batch size
    loss = (
        lambda_coord * (loss_xy + loss_wh)
        + loss_obj_conf
        + lambda_noobj * loss_noobj_conf
        + loss_class
    )

    return loss / batch_size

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
