from ultralytics import YOLO
from pathlib import Path


MODEL_PATH = "best.pt"
TEST_DIR = "test_images"      
OUT_DIR = "pred_labels"       
CONF_THRESH = 0.25            
LOG_EVERY = 50               


def main():
    model = YOLO(MODEL_PATH)

    img_dir = Path(TEST_DIR)
    out_dir = Path(OUT_DIR)
    out_dir.mkdir(exist_ok=True)

    image_paths = sorted([
        p for p in img_dir.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ])

    total = len(image_paths)
    if total == 0:
        raise RuntimeError(f"No images found in folder: {img_dir.resolve()}")

    print(f"Found {total} images in '{TEST_DIR}'. Starting inference...\n")

    for i, img_path in enumerate(image_paths, start=1):
        results = model(str(img_path), conf=CONF_THRESH, verbose=False)
        r = results[0]
        boxes = r.boxes

        txt_path = out_dir / f"{img_path.stem}.txt"

        with open(txt_path, "w") as f:
            if boxes is None or boxes.xywhn is None or len(boxes) == 0:
                # no detections for this image -> leave file empty
                pass
            else:
                cls_ids = boxes.cls.cpu().numpy().astype(int)
                xywhn = boxes.xywhn.cpu().numpy()      # YOLO normalized: x y w h
                confs = boxes.conf.cpu().numpy()

                for cls_id, (xc, yc, w, h), conf in zip(cls_ids, xywhn, confs):
                    f.write(
                        f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f} {conf:.6f}\n"
                    )

        # progress log
        if i % LOG_EVERY == 0 or i == total:
            print(f"Processed {i}/{total} images...")

    print(f"\nDONE! All prediction TXT files saved in: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
