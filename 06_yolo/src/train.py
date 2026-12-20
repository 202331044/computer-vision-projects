import torch
from loss import yolo_loss, get_predictors, NMS, mAP
from utils import adjust_learning_rate, convert_boxes, print_elapsed_time, load_checkpoint
from config import Config as cf
import os
import time

def train(
    model, 
    train_loader,
    optimizer,
    grid_size,
    num_boxes,
    device
):
    """
    Train the YOLO model for one epoch.

    Args:
        model (YOLO): YOLO model to train.
        train_loader (DataLoader): DataLoader for the training dataset.
        optimizer (Optimizer): Optimizer used to update model parameters.
        grid_size (int): Number of grid cells along each image dimension.
        num_boxes (int): Number of bounding box predictors per grid cell.
        device (torch.device): Device used for training (CPU or GPU).

    Returns:
        float: Average training loss weighted by batch size.
    """
    model.train()

    total_loss = 0.0
    total_size = 0

    for imgs, targets, filenames in train_loader:
        imgs = imgs.to(device)
        targets = targets.to(device)

        batch_size = imgs.size(0)

        optimizer.zero_grad()

        predictions = model(imgs)

        loss = yolo_loss(
            targets, 
            predictions,
            grid_size, 
            num_boxes,
        )
        
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * batch_size
        total_size += batch_size

    return total_loss / total_size

def evaluate(
    model, 
    val_loader,
    device,
    grid_size,
    num_boxes,
    num_classes,
    nms_score_threshold,
    nms_iou_threshold,
    map_iou_threshold
):

    """
    Evaluate the YOLO model on the validation dataset.

    Args:
        model (YOLO): YOLO model to evaluate.
        val_loader (DataLoader): DataLoader for the validation dataset.
        device (torch.device): Device used for evaluation.
        grid_size (int): Number of grid cells along each image dimension.
        num_boxes (int): Number of bounding box predictors per grid cell.
        num_classes (int): Number of object classes.
        nms_score_threshold (float): Confidence score threshold for filtering
            predictions before applying NMS.
        nms_iou_threshold (float): IoU threshold used for non-maximum suppression.

    Returns:
        float: Average validation loss weighted by batch size.
    """

    model.eval()

    total_loss = 0.0
    total_size = 0

    nms_results = []
    ground_truths = []

    with torch.no_grad():
        for imgs, targets, filenames in val_loader:
            imgs = imgs.to(device)
            targets = targets.to(device)

            batch_size = imgs.size(0)
            
            predictions = model(imgs)

            loss = yolo_loss(
                targets, 
                predictions, 
                grid_size, 
                num_boxes, 
            )
            
            total_loss += loss.item() * batch_size
            total_size += batch_size

            # Apply non-maximum suppression (NMS)
            for idx in range(batch_size):
                prediction = predictions[idx]
                filename = filenames[idx]

                nms_result = NMS(
                    prediction,
                    filename,
                    grid_size,
                    num_boxes,
                    num_classes,
                    nms_score_threshold,
                    nms_iou_threshold,
                )

                nms_results.extend(nms_result)

                gt_bboxes = convert_boxes(targets[idx], grid_size, num_boxes=1, num_classes=num_classes)
                obj_mask = gt_bboxes[..., 4] > 0
                valid_gt_bboxes = gt_bboxes[obj_mask]
                
                for gt_bbox in valid_gt_bboxes:
                    ground_truths.append({
                            'filename': filename,
                            'box': gt_bbox[:4].tolist(),
                            'class_id': gt_bbox[5:].argmax().item(),
                        })

        map_score = mAP(
            nms_results,
            ground_truths,
            grid_size,
            num_classes,
            iou_threshold = map_iou_threshold
        )
        
    return total_loss / total_size, map_score

def train_model(
    model, 
    train_loader,
    val_loader,
    optimizer,
    grid_size,
    num_boxes,
    num_classes,
    nms_score_threshold,
    nms_iou_threshold,
    map_iou_threshold,
    device,
    epochs,
    checkpoint_path,
    best_model_path
):

    start_epoch, best_loss = load_checkpoint(
        checkpoint_path,
        model,
        optimizer,
        device
    )

    for epoch in range(start_epoch, epochs + 1):
        epoch_start_time = time.perf_counter()

        print(f"\nEpoch [{epoch}/{epochs}]")

        adjust_learning_rate(
            optimizer,
            epoch,
            cf.BASE_LR,
            cf.INITIAL_LR,
            cf.WARMUP_EPOCHS
        )

        train_start_time = time.perf_counter()

        train_loss = train(
            model, 
            train_loader, 
            optimizer,
            grid_size,
            num_boxes,
            device
        )

        print_elapsed_time("Train Time", train_start_time, device)

        val_start_time = time.perf_counter()

        val_loss, map_score = evaluate(
            model, 
            val_loader,
            device,
            grid_size,
            num_boxes,
            num_classes,
            nms_score_threshold,
            nms_iou_threshold,
            map_iou_threshold
        )

        print_elapsed_time("Validation Time", val_start_time, device)

        print(f"\nTrain Loss: {train_loss:.4f}")
        print(f"Validation Loss: {val_loss:.4f}")
        print(f"mAP: {map_score:.4f}")
        
        if best_loss > val_loss:
            best_loss = val_loss
            save_start_time = time.perf_counter()
            torch.save(model.state_dict(), best_model_path)
            print_elapsed_time("Best Model Save Time", save_start_time, device)
            print(f"Best model saved (val_loss: {best_loss:.4f})")

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'best_loss': best_loss,
        }

        checkpoint_start_time = time.perf_counter()
        torch.save(checkpoint, checkpoint_path)
        print_elapsed_time("Checkpoint Save Time", checkpoint_start_time, device)

        print_elapsed_time("\nEpoch Time", epoch_start_time, device)

        print("-" * 40)