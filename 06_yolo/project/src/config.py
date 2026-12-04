from pathlib import Path

class Config:

    # =====================================
    # YOLO DATASET BASE DIRECTORY
    # =====================================
    BASE_DIR = Path("/content/drive/MyDrive/Colab Notebooks/06_yolo")
    PROJ_DIR = BASE_DIR / "project"
    DATA_DIR = BASE_DIR / "data/YOLO"
    DATA_YAML = DATA_DIR / "data.yaml"

    # =====================================
    # Train / Validation Setup
    # =====================================
    EPOCHS = 10
    BATCH_SIZE = 32
    IMAGE_SIZE = 640

    # =====================================
    # Model Setup
    # =====================================
    MODEL_NAME = "yolo11n.pt"

    # =====================================
    # Training Result Path
    # =====================================
    TRAINVAL_PROJECT_DIR = PROJ_DIR / "runs/detect/trainval"
    TEST_PROJECT_DIR = PROJ_DIR / "runs/detect/test"
    EXPERIMENT_NAME = "exp1"

    # =====================================
    # Best Model Path
    # =====================================
    BEST_MODEL_PATH = (
        TRAINVAL_PROJECT_DIR /
        f"{Path(MODEL_NAME).stem}_{EXPERIMENT_NAME}" /
        "weights" /
        "best.pt"
    )

    # =====================================
    # PASCAL VOC 2007
    # =====================================
    XML_2007_DIR = Path("/content/dataset/VOCdevkit/VOC2007/Annotations")
    IMG_2007_DIR = Path("/content/dataset/VOCdevkit/VOC2007/JPEGImages")

    # =====================================
    # PASCAL VOC 2012
    # =====================================
    XML_2012_DIR = Path("/content/dataset/VOCdevkit/VOC2012/Annotations")
    IMG_2012_DIR = Path("/content/dataset/VOCdevkit/VOC2012/JPEGImages")

    # =====================================
    # PASCAL VOC 2007 TEST
    # =====================================
    XML_2007_TEST_DIR = Path("/content/dataset/test/VOCdevkit/VOC2007/Annotations")
    IMG_2007_TEST_DIR = Path("/content/dataset/test/VOCdevkit/VOC2007/JPEGImages")


    # =====================================
    # TRAIN / VALIDATION IMAGES
    # =====================================
    TRAIN_IMG_DIR = DATA_DIR / "images/train"
    VAL_IMG_DIR = DATA_DIR / "images/val"

    # =====================================
    # TRAIN / VALIDATION LABELS
    # =====================================
    TRAIN_LABEL_DIR = DATA_DIR / "labels/train"
    VAL_LABEL_DIR = DATA_DIR / "labels/val"

    # =====================================
    # TEST IMAGES
    # =====================================
    TEST_IMG_DIR = DATA_DIR / "images/test"
    TEST_LABEL_DIR = DATA_DIR / "labels/test"

    # =====================================
    # PASCAL VOC CLASSES
    # =====================================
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

    CLASS_TO_IDX = {
        name: idx for idx, name in enumerate(CLASS_NAMES)
    }
    
    NUM_CLASSES = len(CLASS_NAMES)