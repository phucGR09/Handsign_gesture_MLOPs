import cv2
import numpy as np
import onnxruntime as ort
from pathlib import Path
import json

class HandSignInference:
    def __init__(self, model_path="models/best.onnx"):
        self.model_path = Path(model_path)
        self.session = None
        self.class_names = [
            'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 
            'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 
            'U', 'V', 'W', 'X', 'Y', 'Z', 'del', 'space'
        ]
        self.load_model()
    
    def load_model(self):
        """Load ONNX model"""
        if self.model_path.exists():
            try:
                self.session = ort.InferenceSession(str(self.model_path))
                print(f"Model loaded: {self.model_path}")
            except Exception as e:
                print(f"Error loading model: {e}")
                self.session = None
        else:
            print(f"Model not found: {self.model_path}")
            self.session = None
    
    def preprocess_image(self, image, input_size=640):
        """Preprocess image for YOLO inference"""
        # Resize image
        h, w = image.shape[:2]
        ratio = min(input_size/h, input_size/w)
        new_h, new_w = int(h*ratio), int(w*ratio)
        
        resized = cv2.resize(image, (new_w, new_h))
        
        # Pad image
        padded = np.full((input_size, input_size, 3), 114, dtype=np.uint8)
        padded[:new_h, :new_w] = resized
        
        # Normalize and transpose
        padded = padded.astype(np.float32) / 255.0
        padded = np.transpose(padded, (2, 0, 1))  # HWC to CHW
        padded = np.expand_dims(padded, axis=0)   # Add batch dimension
        
        return padded, ratio
    
    def postprocess_predictions(self, predictions, ratio, conf_threshold=0.5):
        """Postprocess YOLO predictions"""
        if predictions is None or len(predictions) == 0:
            return []
        
        results = []
        for pred in predictions[0]:  # predictions shape: [1, num_detections, 85]
            if len(pred) < 6:
                continue
                
            x_center, y_center, width, height, confidence = pred[:5]
            
            if confidence < conf_threshold:
                continue
            
            # Get class probabilities
            class_probs = pred[5:]
            class_id = np.argmax(class_probs)
            class_conf = class_probs[class_id]
            
            if class_conf < conf_threshold:
                continue
            
            # Convert to corner coordinates and scale back
            x1 = int((x_center - width/2) / ratio)
            y1 = int((y_center - height/2) / ratio)
            x2 = int((x_center + width/2) / ratio)
            y2 = int((y_center + height/2) / ratio)
            
            results.append({
                'class_id': int(class_id),
                'class_name': self.class_names[class_id] if class_id < len(self.class_names) else 'unknown',
                'confidence': float(confidence * class_conf),
                'bbox': [x1, y1, x2, y2]
            })
        
        return results
    
    def predict(self, image):
        """Run inference on image"""
        if self.session is None:
            return []
        
        try:
            # Preprocess
            input_tensor, ratio = self.preprocess_image(image)
            
            # Run inference
            input_name = self.session.get_inputs()[0].name
            predictions = self.session.run(None, {input_name: input_tensor})
            
            # Postprocess
            results = self.postprocess_predictions(predictions, ratio)
            
            return results
        except Exception as e:
            print(f"Inference error: {e}")
            return []
    
    def draw_predictions(self, image, predictions):
        """Draw bounding boxes and labels on image"""
        for pred in predictions:
            x1, y1, x2, y2 = pred['bbox']
            class_name = pred['class_name']
            confidence = pred['confidence']
            
            # Draw bounding box
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label
            label = f"{class_name}: {confidence:.2f}"
            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(image, (x1, y1 - label_h - 10), (x1 + label_w, y1), (0, 255, 0), -1)
            cv2.putText(image, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        
        return image

def main():
    """Main webcam inference loop"""
    # Initialize inference
    inference = HandSignInference()
    
    if inference.session is None:
        print("No model available. Please run training pipeline first or place best.onnx in models/ directory")
        return
    
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    print("Press 'q' to quit, 's' to save prediction")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Run inference
        predictions = inference.predict(frame)
        
        # Draw predictions
        frame_with_preds = inference.draw_predictions(frame.copy(), predictions)
        
        # Display
        cv2.imshow('Handsign Detection', frame_with_preds)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s') and predictions:
            # Save prediction
            timestamp = cv2.getTickCount()
            cv2.imwrite(f'prediction_{timestamp}.jpg', frame_with_preds)
            print(f"Saved prediction with {len(predictions)} detections")
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
