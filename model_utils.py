from ultralytics import YOLO
import cv2


class InfraredTargetDetector:
    def __init__(self, model_path='runs/detect/infrared_yolov8s/weights/best.pt'):
        self.model = YOLO(model_path)

    def predict(self, image_path, conf=0.4):
        """
        对给定路径的图像进行预测。

        :param image_path: 输入图像的路径
        :param conf: 置信度阈值
        :return: 检测结果列表，每个结果包含类别名称、置信度分数和边界框坐标
        """
        results = self.model.predict(source=image_path, conf=conf)
        detections = []
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls)
                label = self.model.names[cls_id]
                confidence = float(box.conf)
                bbox = box.xyxy[0].cpu().numpy().tolist()  # [x1, y1, x2, y2]
                detections.append({
                    'class': label,
                    'confidence': confidence,
                    'bbox': bbox
                })
        return detections

    def detect_and_draw(self, image_path, output_path='output_detection.jpg', conf=0.4):
        """
        对图像进行检测并在原图上绘制检测结果。

        :param image_path: 输入图像的路径
        :param output_path: 输出图像的保存路径
        :param conf: 置信度阈值
        :return: None
        """
        detections = self.predict(image_path, conf)
        img = cv2.imread(image_path)
        for det in detections:
            bbox = det['bbox']
            label = f"{det['class']}: {det['confidence']:.2f}"
            color = (0, 255, 0)  # Green
            cv2.rectangle(img, (int(bbox[0]), int(bbox[1])), (int(bbox[2]), int(bbox[3])), color, 2)
            cv2.putText(img, label, (int(bbox[0]), int(bbox[1]) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        cv2.imwrite(output_path, img)
        print(f"Detection completed and saved to {output_path}")


# 示例使用
if __name__ == '__main__':
    detector = InfraredTargetDetector()
    detector.detect_and_draw('test_infrared_image.png')
