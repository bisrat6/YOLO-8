"""
YOLO Training Script for Google Colab
Supports YOLOv8 (Ultralytics) - Easy to use and Colab-friendly
"""

import torch
import os
from pathlib import Path
from ultralytics import YOLO
import yaml

def check_gpu():
    """Check if GPU is available"""
    if torch.cuda.is_available():
        print(f"✅ GPU Available: {torch.cuda.get_device_name(0)}")
        print(f"   CUDA Version: {torch.version.cuda}")
        print(f"   GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
        return True
    else:
        print("⚠️  GPU not available. Training will be slow on CPU.")
        return False

def setup_colab():
    """Setup environment for Google Colab"""
    # Install ultralytics and roboflow if not already installed
    try:
        import ultralytics
        print("✅ Ultralytics already installed")
    except ImportError:
        print("📦 Installing Ultralytics...")
        os.system("pip install ultralytics")
    
    try:
        import roboflow
        print("✅ Roboflow already installed")
    except ImportError:
        print("📦 Installing Roboflow...")
        os.system("pip install roboflow")
    
    # Check GPU
    check_gpu()

def download_roboflow_dataset(api_key, workspace, project_name, version_num, format_type="yolov8"):
    """
    Download dataset from Roboflow
    
    Args:
        api_key: Roboflow API key
        workspace: Roboflow workspace name
        project_name: Project name
        version_num: Version number
        format_type: Dataset format (default: "yolov8")
    
    Returns:
        Path to dataset YAML file
    """
    from roboflow import Roboflow
    
    print(f"📥 Downloading dataset from Roboflow...")
    print(f"   Workspace: {workspace}")
    print(f"   Project: {project_name}")
    print(f"   Version: {version_num}")
    
    # Initialize Roboflow
    rf = Roboflow(api_key=api_key)
    
    # Get project
    project = rf.workspace(workspace).project(project_name)
    
    # Get version
    version = project.version(version_num)
    
    # Download dataset
    dataset = version.download(format_type)
    
    print(f"✅ Dataset downloaded successfully!")
    print(f"   Dataset location: {dataset.location}")
    
    # Return path to dataset YAML
    config_path = Path(dataset.location) / 'data.yaml'
    return config_path

def create_dataset_config(data_dir, train_dir, val_dir, num_classes, class_names):
    """
    Create dataset configuration YAML file
    
    Args:
        data_dir: Root directory of dataset
        train_dir: Training images directory (relative to data_dir)
        val_dir: Validation images directory (relative to data_dir)
        num_classes: Number of classes
        class_names: List of class names
    """
    config = {
        'path': str(data_dir),
        'train': train_dir,
        'val': val_dir,
        'nc': num_classes,
        'names': class_names
    }
    
    config_path = Path(data_dir) / 'dataset.yaml'
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    print(f"✅ Dataset config created: {config_path}")
    return config_path

def train_yolo(
    model_size='n',  # n, s, m, l, x
    data_yaml=None,
    epochs=100,
    imgsz=640,
    batch=16,
    device=None,
    project='runs/detect',
    name='yolo_train',
    patience=50,
    save=True,
    plots=True,
    val=True
):
    """
    Train YOLO model
    
    Args:
        model_size: Model size - 'n' (nano), 's' (small), 'm' (medium), 'l' (large), 'x' (xlarge)
        data_yaml: Path to dataset YAML file
        epochs: Number of training epochs
        imgsz: Image size for training
        batch: Batch size
        device: Device to use (None for auto, 0 for GPU, 'cpu' for CPU)
        project: Project directory
        name: Experiment name
        patience: Early stopping patience
        save: Save checkpoints
        plots: Generate training plots
        val: Validate during training
    """
    # Auto-detect device if not specified
    if device is None:
        device = 0 if torch.cuda.is_available() else 'cpu'
    
    # Load model
    model_name = f'yolov8{model_size}.pt'
    print(f"📦 Loading model: {model_name}")
    model = YOLO(model_name)
    
    # Train the model
    print(f"\n🚀 Starting training...")
    print(f"   Model: {model_name}")
    print(f"   Epochs: {epochs}")
    print(f"   Image size: {imgsz}")
    print(f"   Batch size: {batch}")
    print(f"   Device: {device}")
    
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=project,
        name=name,
        patience=patience,
        save=save,
        plots=plots,
        val=val,
        # Additional useful parameters
        optimizer='AdamW',  # or 'SGD'
        lr0=0.01,  # Initial learning rate
        lrf=0.01,  # Final learning rate (lr0 * lrf)
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        box=7.5,  # Box loss gain
        cls=0.5,  # Class loss gain
        dfl=1.5,  # DFL loss gain
        pose=12.0,  # Pose loss gain (if pose)
        kobj=1.0,  # Keypoint obj loss gain (if pose)
        label_smoothing=0.0,
        nbs=64,  # Nominal batch size
        hsv_h=0.015,  # Image HSV-Hue augmentation (fraction)
        hsv_s=0.7,  # Image HSV-Saturation augmentation (fraction)
        hsv_v=0.4,  # Image HSV-Value augmentation (fraction)
        degrees=0.0,  # Image rotation (+/- deg)
        translate=0.1,  # Image translation (+/- fraction)
        scale=0.5,  # Image scale (+/- gain)
        shear=0.0,  # Image shear (+/- deg)
        perspective=0.0,  # Image perspective (+/- fraction), range 0-0.001
        flipud=0.0,  # Image flip up-down (probability)
        fliplr=0.5,  # Image flip left-right (probability)
        mosaic=1.0,  # Image mosaic (probability)
        mixup=0.0,  # Image mixup (probability)
        copy_paste=0.0,  # Segment copy-paste (probability)
    )
    
    print(f"\n✅ Training completed!")
    print(f"   Results saved to: {project}/{name}")
    
    return model, results

def validate_model(model_path, data_yaml, imgsz=640, batch=16, device=None):
    """
    Validate trained model
    
    Args:
        model_path: Path to trained model weights
        data_yaml: Path to dataset YAML file
        imgsz: Image size for validation
        batch: Batch size
        device: Device to use
    """
    if device is None:
        device = 0 if torch.cuda.is_available() else 'cpu'
    
    print(f"\n🔍 Validating model: {model_path}")
    model = YOLO(model_path)
    
    metrics = model.val(
        data=data_yaml,
        imgsz=imgsz,
        batch=batch,
        device=device
    )
    
    print(f"\n📊 Validation Results:")
    print(f"   mAP50: {metrics.box.map50:.4f}")
    print(f"   mAP50-95: {metrics.box.map:.4f}")
    
    return metrics

def predict(model_path, source, conf=0.25, imgsz=640, save=True, device=None):
    """
    Run inference on images/videos
    
    Args:
        model_path: Path to trained model weights
        source: Source for prediction (image, video, directory, or webcam)
        conf: Confidence threshold
        imgsz: Image size
        save: Save predictions
        device: Device to use
    """
    if device is None:
        device = 0 if torch.cuda.is_available() else 'cpu'
    
    print(f"\n🔮 Running predictions...")
    model = YOLO(model_path)
    
    results = model.predict(
        source=source,
        conf=conf,
        imgsz=imgsz,
        save=save,
        device=device
    )
    
    return results

# Example usage for Colab
if __name__ == "__main__":
    # Setup Colab environment
    setup_colab()
    
    # Example: Training with custom dataset
    # Uncomment and modify these lines for your dataset
    
    # # 1. Upload your dataset to Colab (or mount Google Drive)
    # # For Google Drive:
    # # from google.colab import drive
    # # drive.mount('/content/drive')
    # 
    # # 2. Define your dataset paths
    # data_dir = Path('/content/dataset')  # or '/content/drive/MyDrive/dataset'
    # train_dir = 'train/images'
    # val_dir = 'val/images'
    # 
    # # 3. Define your classes
    # class_names = ['class1', 'class2', 'class3']  # Replace with your class names
    # num_classes = len(class_names)
    # 
    # # 4. Create dataset config
    # data_yaml = create_dataset_config(data_dir, train_dir, val_dir, num_classes, class_names)
    # 
    # # 5. Train the model
    # model, results = train_yolo(
    #     model_size='n',  # Start with 'n' (nano) for faster training, use 's', 'm', 'l', 'x' for better accuracy
    #     data_yaml=str(data_yaml),
    #     epochs=100,
    #     imgsz=640,
    #     batch=16,  # Adjust based on GPU memory
    #     name='my_yolo_model'
    # )
    # 
    # # 6. Validate the model
    # metrics = validate_model(
    #     model_path='runs/detect/my_yolo_model/weights/best.pt',
    #     data_yaml=str(data_yaml)
    # )
    # 
    # # 7. Run predictions
    # predict(
    #     model_path='runs/detect/my_yolo_model/weights/best.pt',
    #     source='path/to/test/images',
    #     conf=0.25
    # )
    
    # Example: Training with Roboflow dataset
    # Uncomment and modify these lines for Roboflow:
    
    # # Download dataset from Roboflow
    # data_yaml = download_roboflow_dataset(
    #     api_key="YOUR_API_KEY",
    #     workspace="workspace-name",
    #     project_name="project-name",
    #     version_num=1,
    #     format_type="yolov8"
    # )
    # 
    # # Train the model
    # model, results = train_yolo(
    #     model_size='n',
    #     data_yaml=str(data_yaml),
    #     epochs=100,
    #     batch=16
    # )
    
    print("\n📝 Instructions:")
    print("Option 1: Use Roboflow (Recommended)")
    print("  1. Get your API key from https://roboflow.com/")
    print("  2. Use download_roboflow_dataset() function")
    print("  3. Train with the returned config path")
    print("\nOption 2: Use Custom Dataset")
    print("  1. Upload your dataset to Colab or mount Google Drive")
    print("  2. Organize dataset in YOLO format:")
    print("     dataset/")
    print("     ├── train/")
    print("     │   ├── images/")
    print("     │   └── labels/")
    print("     └── val/")
    print("         ├── images/")
    print("         └── labels/")
    print("  3. Use create_dataset_config() function")
    print("  4. Train with the returned config path")

