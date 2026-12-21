"""YOLO person detector, used by the command line and the benchmark. The library works with any AI."""


SURE, MAYBE = 0.4, 0.15     # confidence for "there is a person" and for "there might be one"


def answer(confidence):
    """What to tell the gate about the most certain person in an image: True, None (unsure) or False."""
    return True if confidence >= SURE else None if confidence >= MAYBE else False


class PersonDetector:
    def __init__(self, weights="yolo11n.pt", imgsz=1280):
        try:
            import torch
            from ultralytics import YOLO
        except ImportError as e:
            raise SystemExit('YOLO is missing. Install it with: pip install ultralytics') from e
        self.model, self.imgsz = YOLO(weights), imgsz
        self.device = 0 if torch.cuda.is_available() else "cpu"

    def __call__(self, frame, conf=SURE):
        """List of (x1, y1, x2, y2, confidence) with 0-1 coordinates."""
        r = self.model.predict(frame, imgsz=self.imgsz, classes=[0], conf=conf, device=self.device, verbose=False)[0]
        return [(*map(float, b), float(c)) for b, c in zip(r.boxes.xyxyn.cpu().numpy(), r.boxes.conf.cpu().numpy())]
