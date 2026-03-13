from detection.detect_stream import run_detection

MODEL_PATH = "models/best.pt"

if __name__ == "__main__":
    run_detection(MODEL_PATH)