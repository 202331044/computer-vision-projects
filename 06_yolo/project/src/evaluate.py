from ultralytics import YOLO
from pathlib import Path

def evaluate(config):
    """
    Evaluate the trained YOLO model on the test dataset.
    """

    model_stem = Path(config.MODEL_NAME).stem
    experiment_name = f"{model_stem}_{config.EXPERIMENT_NAME}"

    print("=" * 60)
    print(f"{model_stem} Model Evaluation")
    print(f"Batch Size      : {config.BATCH_SIZE}")
    print(f"Image Size      : {config.IMAGE_SIZE}")
    print("=" * 60)

    print(f"\n[1/2] Loading trained {model_stem} model...")
    best_model = YOLO(config.BEST_MODEL_PATH)

    print("[SUCCESS] Model loaded successfully!")

    print("\n[2/2] Model evaluation started!")

    metrics = best_model.val(
        data=str(config.DATA_YAML),
        split='test',
        imgsz=config.IMAGE_SIZE,
        batch=config.BATCH_SIZE,
        project=str(config.TEST_PROJECT_DIR),
        name=experiment_name
    )

    print("\n" + "=" * 60)
    print("TEST EVALUATION RESULTS")
    print("-" * 60)

    print(f"Precision       : {metrics.box.mp * 100:.2f}%")
    print(f"Recall          : {metrics.box.mr * 100:.2f}%")
    print(f"mAP50           : {metrics.box.map50 * 100:.2f}%")
    print(f"mAP50-95        : {metrics.box.map * 100:.2f}%")

    print("=" * 60)
    print("[SUCCESS] Model evaluation completed!")
    print("=" * 60)

    return metrics