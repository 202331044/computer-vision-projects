

import numpy as np
import torch
import torch.nn as nn
import shutil
import tarfile
import os
import time

def load_checkpoint(
    checkpoint_path,
    model,
    optimizer,
    device
):
    """
    Load model and optimizer states from checkpoint.

    Returns:
        start_epoch (int): Epoch to resume training from.
        best_loss (float): Best loss recorded so far.
    """

    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False
        )

        model.load_state_dict(
            checkpoint['model_state_dict']
        )

        optimizer.load_state_dict(
            checkpoint['optimizer_state_dict']
        )

        start_epoch = checkpoint['epoch'] + 1

        best_loss = checkpoint.get(
            'best_loss',
            float('inf')
        )

        print("=" * 60)
        print("[INFO] Checkpoint found. Resuming training...")
        print(f"[INFO] Checkpoint path : {checkpoint_path}")
        print(f"[INFO] Resumed from epoch : {start_epoch}")
        print(f"[INFO] Best loss so far : {best_loss:.6f}")
        print(f"[INFO] Device : {device}")
        print("[INFO] Model and optimizer states successfully loaded.")
        print("=" * 60)

    else:
        start_epoch = 1
        best_loss = float('inf')

        print("=" * 60)
        print("[INFO] No checkpoint found.")
        print("[INFO] Starting training from scratch...")
        print(f"[INFO] Device : {device}")
        print("=" * 60)

    return start_epoch, best_loss

def print_elapsed_time(name, start_time, device=None):

    if device is not None and str(device) == 'cuda':
        torch.cuda.synchronize()

    elapsed_time = time.perf_counter() - start_time

    minutes = int(elapsed_time // 60)
    seconds = elapsed_time % 60

    print(f"{name}: {minutes}m {seconds:.2f}s")

def convert_boxes(bboxes, grid_size, num_boxes, num_classes):
    """
    Convert grid-relative bounding boxes to normalized image coordinates.

    Args:
        bboxes (Tensor): Input predictions or targets with shape
            [S, S, B * 5 + C] for predictions or [S, S, 5 + C] for targets.
        grid_size (int): Grid size (S).
        num_boxes (int): Number of bounding box predictors (B).
        num_classes (int): Number of object classes (C).

    Returns:
        Tensor: Converted bounding boxes with shape
            [S * S * B, 5 + C].
            Each row contains [x, y, w, h, objectness, class_probs].
            All box coordinates are normalized relative to the image.
    """
    
    class_probs = bboxes[..., num_boxes * 5:]
    boxes = bboxes[..., : num_boxes * 5].reshape(grid_size, grid_size, num_boxes, 5)
    
    grid = torch.arange(grid_size, device=bboxes.device, dtype=bboxes.dtype)
    row = grid.view(grid_size, 1, 1)
    col = grid.view(1, grid_size, 1)

    x, y, w, h, conf = boxes.unbind(-1)

    x = (x + col) / grid_size
    y = (y + row) / grid_size

    converted_boxes = torch.stack([x, y, w, h, conf], dim=-1)
    
    class_probs = class_probs.unsqueeze(2).expand(-1, -1, num_boxes, -1)
    results = torch.cat([
        converted_boxes, class_probs
    ], dim=-1)

    return results.reshape(-1, 5 + num_classes)

def extract_voc_dataset(src, local_tar, extract_path):
    """
    Copy and extract a PASCAL VOC dataset archive.

    Args:
        src (str or Path): Source path of the dataset archive.
        local_tar (str or Path): Local path to save the copied archive.
        extract_path (str or Path): Directory to extract the archive into.

    Returns:
        None
    """
    shutil.copy2(src, local_tar)

    os.makedirs(extract_path, exist_ok=True)

    with tarfile.open(local_tar, 'r') as tar:
        tar.extractall(path=extract_path, filter='data')

def load_dataset(base_dir, extract_dir):
    tar_filenames = ['VOCtrainval_06-Nov-2007.tar', 'VOCtrainval_11-May-2012.tar']

    for tar_filename in tar_filenames:
        src = base_dir / "data" / tar_filename
        local_tar = f'/content/{tar_filename}'
        extract_path = extract_dir

        extract_voc_dataset(src, local_tar, extract_path)

    tar_filename = 'VOCtest_06-Nov-2007.tar'
    src = base_dir / "data" / tar_filename
    local_tar = f'/content/{tar_filename}'
    extract_path = extract_dir / 'test'
        
    extract_voc_dataset(src, local_tar, extract_path)

def build_optimizer(model, opt_type, init_lr, momentum, weight_decay):
    if opt_type.lower() == 'sgd':
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=init_lr,
            momentum=momentum,
            weight_decay=weight_decay
        )
    elif opt_type.lower() == 'adam':
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=init_lr,
            weight_decay=weight_decay
        )
    else:
        raise ValueError(f"Unsupported optimizer: { opt_type}")

    return optimizer

def adjust_learning_rate(optimizer, epoch, base_lr=0.01,
                        init_lr=0.001, warmup_epochs=2):

    if epoch <= warmup_epochs:
        # Linear warm-up
        progress = epoch / warmup_epochs
        lr = init_lr + (base_lr - init_lr) * progress
    elif epoch <= 75:
        lr = base_lr
    elif epoch <= 105:
        lr = 0.001
    else:
        lr = 0.0001

    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

def load_darknet_weights(model, weight_path, num_conv_layers=20):

    with open(weight_path, "rb") as f:
        header = np.fromfile(f, dtype=np.int32, count=3)
        seen = np.fromfile(f, dtype=np.int64, count=1)
        weights = np.fromfile(f, dtype=np.float32)

    conv_layers = (
        [model.conv1[0], model.conv2[0]]
        + [block[0] for block in model.conv3]
        + [block[0] for block in model.conv4]
        + [block[0] for block in model.conv5]
        + [block[0] for block in model.conv6]
    )

    bn_layers = (
        [model.conv1[1], model.conv2[1]]
        + [block[1] for block in model.conv3]
        + [block[1] for block in model.conv4]
        + [block[1] for block in model.conv5]
        + [block[1] for block in model.conv6]
    )

    ptr = 0

    assert num_conv_layers <= len(conv_layers)

    for i in range(num_conv_layers):

        conv = conv_layers[i]
        bn = bn_layers[i]

        num_bn_bias = bn.bias.numel()
        bn_bias = weights[ptr:ptr + num_bn_bias]
        ptr += num_bn_bias

        num_bn_weight = bn.weight.numel()
        bn_weight = weights[ptr:ptr + num_bn_weight]
        ptr += num_bn_weight

        num_running_mean = bn.running_mean.numel()
        bn_running_mean = weights[ptr:ptr + num_running_mean]
        ptr += num_running_mean

        num_running_var = bn.running_var.numel()
        bn_running_var = weights[ptr:ptr + num_running_var]
        ptr += num_running_var

        num_conv_weight = conv.weight.numel()
        conv_weight = weights[ptr:ptr + num_conv_weight]
        ptr += num_conv_weight

        with torch.no_grad():

            bn.bias.copy_(
                torch.from_numpy(
                    bn_bias.copy()
                ).view_as(bn.bias).to(bn.bias.device)
            )

            bn.weight.copy_(
                torch.from_numpy(
                    bn_weight.copy()
                ).view_as(bn.weight).to(bn.weight.device)
            )

            bn.running_mean.copy_(
                torch.from_numpy(
                    bn_running_mean.copy()
                ).view_as(bn.running_mean).to(bn.running_mean.device)
            )

            bn.running_var.copy_(
                torch.from_numpy(
                    bn_running_var.copy()
                ).view_as(bn.running_var).to(bn.running_var.device)
            )

            conv.weight.copy_(
                torch.from_numpy(
                    conv_weight.copy()
                ).view_as(conv.weight).to(conv.weight.device)
            )

    return model