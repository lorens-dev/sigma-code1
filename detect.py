import cv2
from ultralytics import YOLO
import argparse
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="YOLOv8 Drowning Detection")
    parser.add_argument("--model", type=str, required=True, help="Path to YOLOv8 model (.pt)")
    parser.add_argument("--input", type=str, required=True, help="Path to input video")
    parser.add_argument("--output", type=str, default="output.mp4", help="Path to save annotated video")
    parser.add_argument("--conf", type=float, default=0.3, help="Confidence threshold (default=0.3)")
    parser.add_argument("--display", action="store_true", help="Show video live while processing")
    args = parser.parse_args()

    # Load model
    print(f"Loading model: {args.model}")
    model = YOLO(args.model)

    # Open input video
    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        print(f"Error: Cannot open video {args.input}")
        return

    # Video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Output video writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(args.output, fourcc, fps, (w, h))

    print(f"Processing video: {args.input}")
    print(f"Saving annotated video to: {args.output}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Run YOLO detection
        results = model(frame, conf=args.conf)

        # Annotate frame
        annotated_frame = results[0].plot()

        # Save annotated frame
        out.write(annotated_frame)

        # Optionally display
        if args.display:
            cv2.imshow("YOLOv8 Drowning Detection", annotated_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print("Done!")

if __name__ == "__main__":
    main()
