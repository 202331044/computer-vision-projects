from ultralytics import YOLO
from utils import on_fit_epoch_end
from pathlib import Path

def train(config):
    """
    Train YOLO model and evaluate its performance on the validation set.
    """

    model_stem = Path(config.MODEL_NAME).stem
    experiment_name = f"{model_stem}_{config.EXPERIMENT_NAME}"

    print("=" * 60)
    print(f"{model_stem} Model Training")
    print(f"Experiment Name : {experiment_name}")
    print(f"Total Epochs    : {config.EPOCHS}")
    print(f"Batch Size      : {config.BATCH_SIZE}")
    print(f"Image Size      : {config.IMAGE_SIZE}")
    print("=" * 60)

    print(f"\n[1/2] Loading {model_stem} pretrained model...")
    model = YOLO(config.MODEL_NAME)

    print("[SUCCESS] Model loaded successfully!")

    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)

    print(f"\n[2/2] Model training started! (Total Epochs: {config.EPOCHS})")

    results = model.train(
        data=str(config.DATA_YAML),
        epochs=config.EPOCHS,
        batch=config.BATCH_SIZE,
        imgsz=config.IMAGE_SIZE,
        project=str(config.TRAINVAL_PROJECT_DIR),
        name=experiment_name
    )

    print("\n" + "=" * 60)
    print("[SUCCESS] Model training completed!")
    print(f"Best Model      : {config.BEST_MODEL_PATH}")
    print("=" * 60)

    return results