import torch
from pathlib import Path

class Config:
    # =========================
    # Dataset Paths
    # =========================
    BASE_DIR = Path("/content/drive/MyDrive/Colab Notebooks/06_yolo")
    DATA_DIR = BASE_DIR / 'data'
    EXTRACT_DIR = Path('/content/dataset')

    # =========================
    # Dataset Configuration
    # =========================
    CLASS_NAMES = [
            "aeroplane",
            "bicycle",
            "bird",
            "boat",
            "bottle",
            "bus",
            "car",
            "cat",
            "chair",
            "cow",
            "diningtable",
            "dog",
            "horse",
            "motorbike",
            "person",
            "pottedplant",
            "sheep",
            "sofa",
            "train",
            "tvmonitor",
        ]

    CLASS_TO_IDX  = { name: idx for idx, name in enumerate(CLASS_NAMES)}
    NUM_CLASSES = len(CLASS_NAMES)

    # =========================
    # Model Configuration
    # =========================
    NUM_BOXES = 2
    NUM_CLASSES = 20
    GRID_SIZE = 7

    TARGET_WIDTH = 448
    TARGET_HEIGHT = 448

    DROP_OUT = 0.5

    # =========================
    # Training Configuration
    # =========================
    EPOCHS = 1
    BATCH_SIZE = 32

    # =========================
    # Optimizer Configuration
    # =========================
    OPTIMIZER = "SGD"
    BASE_LR = 1e-2
    INITIAL_LR = 1e-3
    MOMENTUM = 0.9
    WEIGHT_DECAY = 0.0005
    
    # =========================
    # Learning Rate Scheduler
    # =========================
    WARMUP_EPOCHS = 10

    LR_STAGE_1 = 75
    LR_STAGE_2 = 105
    LR_STAGE_3 = 135

    # =========================
    # Evaluation Configuration
    # =========================
    # Minimum detection score for retaining predicted bounding boxes.
    # Detection score = objectness confidence * class probability.
    NMS_SCORE_THRESHOLD = 0.4

    # IoU threshold for suppressing overlapping detections of the same class.
    NMS_IOU_THRESHOLD = 0.5
    
    # IoU threshold for determining true positive detections during mAP evaluation..
    MAP_IOU_THRESHOLD = 0.5
    
    # =========================
    # Device Configuration
    # =========================
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # =========================
    # Pretrained Weights
    # =========================
    WEIGHT_PATH = "../weights/extraction.weights"
    NUM_PRETRAINED_CONV_LAYERS = 20

    # =========================
    # Checkpoint Configuration
    # =========================
    # Path for saving and resuming the latest training state.
    CHECKPOINT_PATH = 'checkpoint.pth'
    
    # Path for saving the model with the best validation performance.
    BEST_MODEL_PATH = 'best_model.pth'