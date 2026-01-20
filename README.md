# YOLO Training for Google Colab

This repository contains a complete YOLO training pipeline optimized for Google Colab using YOLOv8 (Ultralytics).

## Files

- **`yolo_training_colab.ipynb`**: Jupyter notebook ready to use in Google Colab
- **`yolo_training_colab.py`**: Python script with reusable functions

## Quick Start

### Option 1: Use the Jupyter Notebook (Recommended)

1. Open `yolo_training_colab.ipynb` in Google Colab
2. Run cells sequentially
3. Choose your dataset source:
   - **Roboflow** (Recommended): Download directly from Roboflow
   - **Upload**: Upload a zip file to Colab
   - **Google Drive**: Mount and use dataset from Drive

### Option 2: Use the Python Script

#### With Roboflow Dataset (Recommended)

```python
from yolo_training_colab import setup_colab, train_yolo, download_roboflow_dataset

# Setup environment
setup_colab()

# Download dataset from Roboflow
data_yaml = download_roboflow_dataset(
    api_key="YOUR_API_KEY",
    workspace="roboflow-universe-projects",
    project_name="license-plate-recognition-rxg4e",
    version_num=11,
    format_type="yolov8"
)

# Train model
model, results = train_yolo(
    model_size='n',
    data_yaml=str(data_yaml),
    epochs=100,
    batch=16
)
```

#### With Custom Dataset

```python
from yolo_training_colab import setup_colab, train_yolo, create_dataset_config

# Setup environment
setup_colab()

# Create dataset config
data_yaml = create_dataset_config(
    data_dir='/content/dataset',
    train_dir='train/images',
    val_dir='val/images',
    num_classes=3,
    class_names=['class1', 'class2', 'class3']
)

# Train model
model, results = train_yolo(
    model_size='n',
    data_yaml=str(data_yaml),
    epochs=100,
    batch=16
)
```

## Dataset Sources

### Option 1: Roboflow (Recommended)

The easiest way to get started is using Roboflow datasets:

1. Get your API key from [Roboflow](https://roboflow.com/)
2. Use the `download_roboflow_dataset()` function or the notebook cell
3. The dataset.yaml file is automatically created

Example:
```python
from roboflow import Roboflow

rf = Roboflow(api_key="YOUR_API_KEY")
project = rf.workspace("workspace-name").project("project-name")
version = project.version(1)
dataset = version.download("yolov8")
```

### Option 2: Custom Dataset

Your dataset should be organized in YOLO format:

```
dataset/
├── train/
│   ├── images/
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   └── ...
│   └── labels/
│       ├── image1.txt
│       ├── image2.txt
│       └── ...
└── val/
    ├── images/
    │   ├── image1.jpg
    │   └── ...
    └── labels/
        ├── image1.txt
        └── ...
```

### Label Format

Each label file (.txt) should contain one line per object:
```
class_id center_x center_y width height
```

All coordinates are normalized (0-1):
- `center_x`, `center_y`: Center coordinates of bounding box
- `width`, `height`: Width and height of bounding box

Example:
```
0 0.5 0.5 0.3 0.4
1 0.2 0.3 0.1 0.2
```

## Model Sizes

- **n (nano)**: Fastest, smallest model (~6M parameters)
- **s (small)**: Good balance (~11M parameters)
- **m (medium)**: Better accuracy (~26M parameters)
- **l (large)**: High accuracy (~44M parameters)
- **x (xlarge)**: Best accuracy (~68M parameters)

## Training Parameters

Key parameters you can adjust:

- **epochs**: Number of training epochs (default: 100)
- **batch**: Batch size (default: 16, adjust based on GPU memory)
- **imgsz**: Image size (default: 640, can use 1280 for better accuracy)
- **model_size**: Model size - 'n', 's', 'm', 'l', 'x'
- **lr0**: Initial learning rate (default: 0.01)
- **patience**: Early stopping patience (default: 50)

## GPU Requirements

- **Minimum**: T4 GPU (free tier in Colab)
- **Recommended**: V100 or A100 for faster training
- **Batch size**: Adjust based on GPU memory:
  - T4: batch=8-16
  - V100: batch=16-32
  - A100: batch=32-64

## Output

After training, you'll find:

- **`runs/detect/yolo_train/weights/best.pt`**: Best model weights (use this for inference)
- **`runs/detect/yolo_train/weights/last.pt`**: Last checkpoint
- **`runs/detect/yolo_train/results.png`**: Training curves
- **`runs/detect/yolo_train/confusion_matrix.png`**: Confusion matrix
- **`runs/detect/yolo_train/val_batch0_pred.jpg`**: Validation predictions

## Tips

1. **Start small**: Begin with model_size='n' and fewer epochs to test your setup
2. **Monitor training**: Watch the training curves to detect overfitting
3. **Adjust batch size**: If you get OOM errors, reduce batch size
4. **Use early stopping**: Set patience to stop training when validation mAP stops improving
5. **Data quality**: Ensure your dataset is well-labeled and balanced

## Troubleshooting

### Out of Memory (OOM)
- Reduce batch size: `batch=8` or `batch=4`
- Reduce image size: `imgsz=416` instead of `640`
- Use smaller model: `model_size='n'` instead of larger models

### Low mAP (Mean Average Precision)
- Increase training epochs
- Use larger model size
- Improve dataset quality (more images, better labels)
- Adjust learning rate
- Increase data augmentation

### Training is slow
- Ensure GPU is enabled in Colab (Runtime → Change runtime type → GPU)
- Use smaller model size for faster training
- Reduce image size
- Reduce batch size (though this may slow convergence)

## Resources

- [Ultralytics YOLOv8 Documentation](https://docs.ultralytics.com/)
- [YOLOv8 GitHub](https://github.com/ultralytics/ultralytics)
- [Roboflow](https://roboflow.com/) - Dataset platform with pre-labeled datasets
- [YOLO Format Guide](https://roboflow.com/formats/yolo-format)

## License

This code is provided as-is for educational and research purposes.

