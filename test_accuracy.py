import cv2
import argparse
from detector import TrafficDetector

def calculate_metrics(true_positives, false_positives, false_negatives):
    """
    Calculates Precision, Recall, and F1-Score based on the given metrics.
    """
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    return precision, recall, f1_score

def run_test(video_path):
    """
    Runs the accuracy test by comparing model output with user-provided ground truth.
    """
    detector = TrafficDetector()
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Error: Could not open video file. Please check the path.")
        return

    # Total counts for all frames
    total_car_tp = 0
    total_car_fp = 0
    total_car_fn = 0
    total_person_tp = 0
    total_person_fp = 0
    total_person_fn = 0
    total_frames_processed = 0

    print("Starting accuracy test. You will be shown a processed image of a frame.")
    print("Please open the generated image file and provide the actual counts based on what you see.")
    print("Type 'quit' to exit the program at any time.")

    # Process every 30th frame to get a good sample from the video
    frame_interval = 30
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        if frame_count % frame_interval != 0:
            continue

        # Process the frame with the detector
        processed_frame = detector.detect_traffic(frame)
        model_cars = detector.total_cars
        model_people = detector.total_people

        # Save the processed frame to a file so the user can see it
        image_filename = f"frame_{frame_count}.png"
        cv2.imwrite(image_filename, processed_frame)
        
        # Get user input for ground truth
        try:
            print(f"\n--- Frame {frame_count} ---")
            print(f"Image saved as: {image_filename}")
            print(f"Model detected: {model_cars} cars, {model_people} people")
            
            user_input = input("Enter actual number of cars (or 'quit' to exit): ")
            if user_input.lower() == 'quit':
                break
            ground_truth_cars = int(user_input)
            
            user_input = input("Enter actual number of people (or 'quit' to exit): ")
            if user_input.lower() == 'quit':
                break
            ground_truth_people = int(user_input)

            # Simple metric calculation for this frame
            car_tp = min(ground_truth_cars, model_cars)
            car_fp = max(0, model_cars - ground_truth_cars)
            car_fn = max(0, ground_truth_cars - model_cars)
            
            person_tp = min(ground_truth_people, model_people)
            person_fp = max(0, model_people - ground_truth_people)
            person_fn = max(0, ground_truth_people - model_people)
            
            # Accumulate totals
            total_car_tp += car_tp
            total_car_fp += car_fp
            total_car_fn += car_fn
            total_person_tp += person_tp
            total_person_fp += person_fp
            total_person_fn += person_fn
            total_frames_processed += 1

        except ValueError:
            print("Invalid input. Please enter an integer or 'quit'.")
            continue
        except KeyboardInterrupt:
            break

    cap.release()

    if total_frames_processed > 0:
        print("\n--- Final Results ---")
        
        # Car Metrics
        car_precision, car_recall, car_f1 = calculate_metrics(total_car_tp, total_car_fp, total_car_fn)
        print(f"Car Metrics:")
        print(f"  Precision: {car_precision:.2f}")
        print(f"  Recall:    {car_recall:.2f}")
        print(f"  F1-Score:  {car_f1:.2f}")
        
        # Person Metrics
        person_precision, person_recall, person_f1 = calculate_metrics(total_person_tp, total_person_fp, total_person_fn)
        print(f"\nPerson Metrics:")
        print(f"  Precision: {person_precision:.2f}")
        print(f"  Recall:    {person_recall:.2f}")
        print(f"  F1-Score:  {person_f1:.2f}")
    else:
        print("No frames were processed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run accuracy test for traffic detection model.")
    parser.add_argument("video_file", type=str, help="Path to the video file to test.")
    args = parser.parse_args()
    
    run_test(args.video_file)
