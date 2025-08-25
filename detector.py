import cv2
import numpy as np
from ultralytics import YOLO
import torch # Import PyTorch
from colors import get_hsv_range, get_bgr_color

class TrafficDetector:
    """
    Handles traffic detection using a YOLO model.
    """
    def __init__(self, model_size='n'):
        # Use a smaller, faster model variant and set to half precision
        model_path = f'yolov8{model_size}.pt'
        self.model = YOLO(model_path)
        
        # Move model to GPU and enable half-precision (FP16) for faster inference
        if torch.cuda.is_available():
            self.model.to('cuda').half()
        else:
            print("CUDA not available. Running on CPU.")

        self.counting_line_y = None
        self.counted_cars_ids = set()
        self.counted_people_ids = set()
        self.total_cars = 0
        self.total_people = 0
        # Lower confidence threshold slightly to catch more objects, then filter.
        self.confidence_threshold = 0.4
        self.iou_threshold = 0.5 # IOU threshold for Non-Maximum Suppression

    # Use a more generic method for color detection
    def get_car_color(self, roi):
        """
        Determines the color of a car based on its HSV properties.
        """
        if roi is None or roi.size == 0:
            return None

        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        # Check for blue color using the predefined ranges
        blue_ranges = get_hsv_range('blue')
        is_blue_car = False
        
        for (lower, upper) in blue_ranges:
            mask = cv2.inRange(hsv_roi, lower, upper)
            blue_pixel_count = cv2.countNonZero(mask)
            total_pixels = roi.shape[0] * roi.shape[1]
            
            if total_pixels > 0 and (blue_pixel_count / total_pixels) > 0.25:
                is_blue_car = True
                break
        
        return 'blue' if is_blue_car else 'other'

    def detect_traffic(self, frame):
        """
        Performs object detection, counting, and drawing on a single video frame.
        """
        if self.counting_line_y is None:
            self.counting_line_y = int(frame.shape[0] * 0.6)

        # Optimize the `track` call
        results = self.model.track(
            frame, 
            persist=True, 
            classes=[0, 2], 
            verbose=False,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            device='cuda' if torch.cuda.is_available() else 'cpu'
        )

        if results and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
            ids = results[0].boxes.id.cpu().numpy().astype(int)
            class_ids = results[0].boxes.cls.cpu().numpy().astype(int)
            
            cars = []
            people = []
            
            for i in range(len(boxes)):
                box = boxes[i]
                obj_id = ids[i]
                class_id = class_ids[i]
                
                if class_id == 2:  # Car
                    cars.append((box, obj_id))
                elif class_id == 0:  # Person
                    people.append((box, obj_id))

            # Process cars first
            for car_box, car_id in cars:
                x1, y1, x2, y2 = car_box
                centroid_y = int((y1 + y2) / 2)
                
                if car_id not in self.counted_cars_ids and centroid_y > self.counting_line_y:
                    self.counted_cars_ids.add(car_id)

                car_roi = frame[y1:y2, x1:x2]
                car_color = self.get_car_color(car_roi)
                
                if car_color == 'blue':
                    color = get_bgr_color('red')
                    label = "Blue Car"
                else:
                    color = get_bgr_color('blue')
                    label = "Car"
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{label} ID: {car_id}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # Process people
            for person_box, person_id in people:
                x1_p, y1_p, x2_p, y2_p = person_box
                centroid_y_p = int((y1_p + y2_p) / 2)
                
                is_inside_vehicle = False
                for car_box, _ in cars:
                    x1_c, y1_c, x2_c, y2_c = car_box
                    if (x1_p > x1_c and y1_p > y1_c and x2_p < x2_c and y2_p < y2_c):
                        is_inside_vehicle = True
                        break
                
                if not is_inside_vehicle:
                    if person_id not in self.counted_people_ids and centroid_y_p > self.counting_line_y:
                        self.counted_people_ids.add(person_id)
                    
                    color = get_bgr_color('green')
                    label = "Person"
                    cv2.rectangle(frame, (x1_p, y1_p), (x2_p, y2_p), color, 2)
                    cv2.putText(frame, f"{label} ID: {person_id}", (x1_p, y1_p - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        self.total_cars = len(self.counted_cars_ids)
        self.total_people = len(self.counted_people_ids)
        
        cv2.line(frame, (0, self.counting_line_y), (frame.shape[1], self.counting_line_y), (0, 255, 255), 2)
        cv2.putText(frame, f"Total Cars: {self.total_cars}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(frame, f"Total People: {self.total_people}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        return frame