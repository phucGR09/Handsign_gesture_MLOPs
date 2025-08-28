import time
from collections import deque

class HandSignProcessor:
    def __init__(self, class_names, cooldown_time=1.0):
        self.class_names = class_names
        self.cooldown_time = cooldown_time
        self.prev_label = None
        self.last_time = time.time()
        self.null_detected = False
        self.word_buffer = deque()

    def reset(self):
        """Reset internal states (if needed during runtime)."""
        self.prev_label = None
        self.last_time = time.time()
        self.null_detected = False
        self.word_buffer.clear()

    def process_detections(self, detections, confidence_threshold=0.5):
        """
        Process model detections and update the word buffer with new characters.

        Args:
            detections (list): A list of detection boxes (YOLO format with cls and conf).
            confidence_threshold (float): Minimum confidence to consider a detection valid.
        Returns:
            str: Current constructed sentence from buffer.
        """
        now = time.time()

        for box in detections:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = self.class_names[cls_id]

            if conf < confidence_threshold:
                continue

            if label == "NULL":
                self.null_detected = True
                return self.get_sentence()

            if label == "DELETE":
                if self.word_buffer:
                    self.word_buffer.pop()
                self.prev_label = None
                self.null_detected = False
                return self.get_sentence()

            if label == "SPACE":
                if not self.word_buffer or self.word_buffer[-1] != " ":
                    self.word_buffer.append(" ")
                self.prev_label = None
                self.null_detected = False
                return self.get_sentence()

            if (
                label != self.prev_label
                or (now - self.last_time > self.cooldown_time)
                or self.null_detected
            ):
                self.word_buffer.append(label)
                self.prev_label = label
                self.last_time = now
                self.null_detected = False

        return self.get_sentence()

    def get_sentence(self):
        """Return current sentence from buffer."""
        return "".join(self.word_buffer)


# Example usage (to integrate into main loop):
# processor = HandSignProcessor(class_names)
# sentence = processor.process_detections(results[0].boxes)  # results from YOLO.predict()
# Then render `sentence` to your whiteboard or console

