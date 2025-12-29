from ultralytics import YOLO
import torch

def train_model():
    # Check GPU availability
    device = 0 if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Load pretrained model (YOLOv8s is a good balance between speed and accuracy)
    model = YOLO('yolov8s.pt')

    # Start training
    results = model.train(
        data='data.yaml',
        epochs=200,               # Adjust based on your needs
        imgsz=640,                # Image size can be adjusted based on the dataset
        batch=16,                 # Reduce if you encounter out-of-memory issues
        name='infrared_yolov8s',
        project='runs/detect',
        save=True,
        save_period=10,           # Save every 10 epochs
        device=device,
        workers=4,
        patience=50,              # Early stopping after 50 epochs without improvement
        optimizer='AdamW',
        lr0=0.001,                # Initial learning rate
        augment=True              # Enable data augmentation
    )

    print("Training completed!")
    return results

if __name__ == '__main__':
    train_model()
