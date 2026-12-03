from ultralytics import YOLO

def evaluate(config):
    """
    Evaluate the trained YOLO model on the test dataset.
    """

    print("=" * 60)
    print("Model Evaluation")
    print(f"Batch Size     : {config.BATCH_SIZE}")
    print(f"Image Size     : {config.IMAGE_SIZE}")
    print("=" * 60)

    print(f"\n[1/2] Loading trained model...")
    best_model = YOLO(config.BEST_MODEL_PATH)

    print("[SUCCESS] Model loaded successfully!")

    print("\n[2/2] Model evaluation started!")

    metrics = best_model.val(
        data=str(config.DATA_YAML),
        split='test',
        imgsz=config.IMAGE_SIZE,
        batch=config.BATCH_SIZE
    )

    print("\n" + "-" * 60)
    print("Test Dataset Evaluation Results")
    print("-" * 60)

    print(f"mAP50          : {metrics.box.map50 * 100:.2f}%")
    print(f"mAP50-95       : {metrics.box.map * 100:.2f}%")
    print(f"Precision      : {metrics.box.mp * 100:.2f}%")
    print(f"Recall         : {metrics.box.mr * 100:.2f}%")

    print("-" * 60)

    print("\n" + "=" * 60)
    print("[SUCCESS] Model evaluation completed!")
    print("=" * 60)

    print("\nTest Evaluation Finished Successfully!")

    return metrics