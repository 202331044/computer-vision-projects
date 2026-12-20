import torch
from dataset import VOCDataset
from torchvision import transforms
from torch.utils.data import DataLoader
from train import train_model
from model import YOLO
from torch.utils.data import ConcatDataset
from utils import load_darknet_weights, build_optimizer, load_dataset, print_elapsed_time
from config import Config as cf
import time

def run():
    """
    Train and validate the YOLO model using the
    PASCAL VOC 2007 and 2012 datasets.

    The training pipeline consists of the following steps:
        1. Initialize the YOLO model.
        2. Load pretrained Darknet weights.
        3. Build the optimizer.
        4. Load and combine VOC 2007 and 2012 datasets.
        5. Create training and validation DataLoaders.
        6. Train and validate the model.

    Training configurations and hyperparameters are
    managed separately in config.py through the Config class.

    Checkpoint management, including saving and resuming
    training, is handled by train_model().

    Returns:
        None
    """
    total_start_time = time.perf_counter()

    # 1. Initialize model
    start_time = time.perf_counter()

    model = YOLO(
        cf.GRID_SIZE, 
        cf.NUM_BOXES, 
        cf.NUM_CLASSES,
        cf.DROP_OUT
    )

    model = load_darknet_weights(
        model=model,
        weight_path=cf.WEIGHT_PATH,
        num_conv_layers=cf.NUM_PRETRAINED_CONV_LAYERS
    )

    model.to(cf.DEVICE)

    optimizer = build_optimizer(
        model, 
        cf.OPTIMIZER, 
        cf.INITIAL_LR, 
        cf.MOMENTUM, 
        cf.WEIGHT_DECAY
    )

    print_elapsed_time("Model Initialization", start_time, cf.DEVICE)

    # 2. Load dataset
    print("\n[Data Loading]")
    start_time = time.perf_counter()

    load_dataset(cf.BASE_DIR, cf.EXTRACT_DIR)
    print_elapsed_time("Dataset Download / Extraction", start_time, cf.DEVICE)

    # 3. Create train and validation datasets
    print("\n[Dataset Creation]")
    start_time = time.perf_counter()

    transform = transforms.ToTensor()

    train_2007_dataset = VOCDataset(
        year='2007',
        image_set="train",
        grid_size=cf.GRID_SIZE,
        class_to_idx=cf.CLASS_TO_IDX,
        width=cf.TARGET_WIDTH, 
        height=cf.TARGET_HEIGHT,
        transform=transform
    )
    
    train_2012_dataset = VOCDataset(
        year='2012',
        image_set="train",
        grid_size=cf.GRID_SIZE,
        class_to_idx=cf.CLASS_TO_IDX,
        width=cf.TARGET_WIDTH, 
        height=cf.TARGET_HEIGHT,
        transform=transform
    )

    val_2007_dataset =  VOCDataset(
        year='2007',
        image_set="val",
        grid_size=cf.GRID_SIZE,
        class_to_idx=cf.CLASS_TO_IDX,
        width=cf.TARGET_WIDTH, 
        height=cf.TARGET_HEIGHT,
        transform=transform
    )

    val_2012_dataset =  VOCDataset(
        year='2012',
        image_set="val",
        grid_size=cf.GRID_SIZE,
        class_to_idx=cf.CLASS_TO_IDX,
        width=cf.TARGET_WIDTH, 
        height=cf.TARGET_HEIGHT,
        transform=transform
    )

    print_elapsed_time("Dataset Creation", start_time, cf.DEVICE)

    # 4. Create DataLoaders
    print("\n[DataLoader Creation]")
    start_time = time.perf_counter()

    train_dataset = ConcatDataset([
        train_2007_dataset,
        train_2012_dataset
    ])

    val_dataset = ConcatDataset([
        val_2007_dataset,
        val_2012_dataset
    ])

    train_loader = DataLoader(
        train_dataset, 
        batch_size=cf.BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset, 
        batch_size=cf.BATCH_SIZE,
        shuffle=False,
    )

    print_elapsed_time("DataLoader Creation", start_time, cf.DEVICE)

    print("\nData Loading Complete")
    print(f"Train Dataset Size: {len(train_dataset)}")
    print(f"Validation Dataset Size: {len(val_dataset)}")
    
    # 5. Train model
    print("\n[Training]")
    training_start_time = time.perf_counter()

    train_model(
        model, 
        train_loader,
        val_loader,
        optimizer,
        cf.GRID_SIZE, 
        cf.NUM_BOXES,
        cf.NUM_CLASSES ,
        cf.NMS_SCORE_THRESHOLD,
        cf.NMS_IOU_THRESHOLD,
        cf.MAP_IOU_THRESHOLD,
        cf.DEVICE,
        cf.EPOCHS,
        cf.CHECKPOINT_PATH,
        cf.BEST_MODEL_PATH
    )
    
    print_elapsed_time("Total Training Time", training_start_time, cf.DEVICE)

    # 6. Total execution time
    print("\n" + "=" * 40)
    print_elapsed_time("Total Execution Time", total_start_time, cf.DEVICE)
    print("=" * 40)

if __name__ == '__main__':
    run()