from ultralytics import YOLO
import cv2

def detect_image(image_path, output_path='output_detection.jpg'):
    # Load trained model
    model = YOLO('runs/detect/infrared_yolov8s3/weights/best.pt')

    # Perform prediction
    results = model.predict(
        source=image_path,
        conf=0.4,                  # Confidence threshold
        iou=0.5,
        save=True,
        project='runs/detect/predict',
        name='result',
        exist_ok=True
    )

    # Extract and save results (optional)
    for r in results:
        im = r.plot()  # Plot bounding boxes and labels
        cv2.imwrite(output_path, im)
        print(f"Detection completed, saved to {output_path}")

        # Print detected objects
        for box in r.boxes:
            cls_name = model.names[int(box.cls)]
            conf = float(box.conf)
            print(f"Detected: {cls_name} (Confidence: {conf:.3f})")

    return output_path

if __name__ == '__main__':
    detect_image('test_infrared_image.png')
