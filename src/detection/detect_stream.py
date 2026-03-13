import cv2
from ultralytics import YOLO

def run_detection(model_path, camera_index=0):

    # Load trained YOLO model
    model = YOLO(model_path)

    # Open webcam / camera
    cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        print("Error: Could not open camera")
        return

    print("Starting plastic detection... Press 'q' to quit")

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        # Run YOLO detection
        results = model(frame)

        # Draw bounding boxes
        annotated_frame = results[0].plot()

        # Show output
        cv2.imshow("Underwater Plastic Detection", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()