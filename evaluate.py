import torch
from ultralytics import YOLO

def evaluate_model():
    model = YOLO('runs/detect/infrared_yolov8s3/weights/best.pt')

    # Evaluate on validation set
    metrics = model.val(
        data='data.yaml',
        split='val',               # Or 'test' if evaluating on the test set
        batch=16,
        imgsz=640,
        device=0 if torch.cuda.is_available() else 'cpu',
        save_json=True,            # Save COCO format results for further analysis
        conf=0.001,
        iou=0.6
    )

    # Output key metrics
    print(f"mAP@0.5: {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.p.item():.4f}")
    print(f"Recall: {metrics.box.r.mean():.4f}")

    # Output AP per class
    print("\nAP per class:")
    for i, name in enumerate(metrics.names.values()):
        if i < len(metrics.box.ap):
            print(f"  {name}: {metrics.box.ap[i]:.4f}")
        else:
            print(f"  {name}: 数据不足，无法显示")


if __name__ == '__main__':
    evaluate_model()
