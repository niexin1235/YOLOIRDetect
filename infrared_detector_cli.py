import argparse
from model_utils import InfraredTargetDetector
import cv2


def main():
    parser = argparse.ArgumentParser(description="Infrared Target Detection System")
    parser.add_argument('--input', type=str, required=True, help='Path to input image or video file.')
    parser.add_argument('--output', type=str, default='output.jpg', help='Path to save the output.')
    parser.add_argument('--conf', type=float, default=0.4, help='Confidence threshold.')

    args = parser.parse_args()

    detector = InfraredTargetDetector()

    if args.input.lower().endswith(('jpg', 'jpeg', 'png')):
        detector.detect_and_draw(args.input, args.output, args.conf)
    elif args.input.lower().endswith(('mp4', 'avi')):
        cap = cv2.VideoCapture(args.input)
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*'XVID'), 20.0, (frame_width, frame_height))

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Convert frame to image path temporarily for prediction
            temp_img_path = 'temp_frame.jpg'
            cv2.imwrite(temp_img_path, frame)
            detections = detector.predict(temp_img_path, args.conf)

            for det in detections:
                bbox = det['bbox']
                label = f"{det['class']}: {det['confidence']:.2f}"
                color = (0, 255, 0)  # Green
                cv2.rectangle(frame, (int(bbox[0]), int(bbox[1])), (int(bbox[2]), int(bbox[3])), color, 2)
                cv2.putText(frame, label, (int(bbox[0]), int(bbox[1]) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

            out.write(frame)

        cap.release()
        out.release()
        print(f"Video detection completed and saved to {args.output}")
    else:
        print("Unsupported file format.")


if __name__ == "__main__":
    main()
