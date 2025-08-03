from ultralytics import YOLO


if __name__ == "__main__":
    # Load a model
    # model = YOLO("yolov8n.yaml")
    model = YOLO('runs/epoch100_nopretrain_yolov8n_coslr_mixup0.1/weights/last.pt')

    # Evaluate model performance on the validation set
    model.val()