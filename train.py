from ultralytics import YOLO


if __name__ == "__main__":
    # Load a model
    model = YOLO("yolov8n.yaml")
    # model = YOLO("yolov8n.pt")

    # Train the mode
    model.train(
        data="msmt.yaml",  # path to dataset YAML
        epochs=100,  # number of training epochs
        imgsz=640,  # training image size
        device=0,  # device to run on, i.e. device=0 or device=0,1,2,3 or device=cpu
        batch=32,
        project='runs',
        name='epoch100_nopretrain_yolov8n_coslr_mixup1.0',
        cos_lr=True,
        mixup=1.0,
    )

    # Evaluate model performance on the validation set
    model.val()