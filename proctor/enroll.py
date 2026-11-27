"""Candidate enrollment: store a reference face embedding used for identity verification."""
import numpy as np


def enroll_path(cfg, candidate):
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in candidate)
    return cfg.enroll_dir / f"{safe}.npy"


def load_enrollment(cfg, candidate):
    p = enroll_path(cfg, candidate)
    return np.load(p) if p.exists() else None


def enroll_from_image(cfg, face_engine, candidate, image_path):
    import cv2
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    faces = face_engine.detect(img)
    if not faces:
        raise ValueError("No face found in the enrollment image")
    feat = face_engine.embed(img, face_engine.largest(faces))
    if feat is None:
        raise RuntimeError("Face recognition model missing. Run: python main.py setup")
    np.save(enroll_path(cfg, candidate), feat)
    return enroll_path(cfg, candidate)


def enroll_from_webcam(cfg, face_engine, candidate, camera=0, samples=5):
    """Show the webcam; press SPACE to capture a sample (averaged over `samples` captures), Q to abort."""
    import cv2
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {camera}")
    feats = []
    try:
        while len(feats) < samples:
            ok, frame = cap.read()
            if not ok:
                break
            view = frame.copy()
            cv2.putText(view, f"SPACE = capture ({len(feats)}/{samples})  Q = quit", (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow("Enrollment", view)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == 32:
                faces = face_engine.detect(frame)
                if len(faces) != 1:
                    print("Need exactly one face in view, try again.")
                    continue
                f = face_engine.embed(frame, faces[0])
                if f is None:
                    raise RuntimeError("Face recognition model missing. Run: python main.py setup")
                feats.append(f)
    finally:
        cap.release()
        cv2.destroyAllWindows()
    if not feats:
        raise RuntimeError("No samples captured")
    mean = np.mean(np.vstack(feats), axis=0, keepdims=True).astype(np.float32)
    np.save(enroll_path(cfg, candidate), mean)
    return enroll_path(cfg, candidate)
