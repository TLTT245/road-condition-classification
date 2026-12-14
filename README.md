# Road Condition Classification and Segmentation

Classifies road photos as **damaged**, **flooded** or **good**, and overlays road segmentation on video.

| File | Purpose |
|---|---|
| `train_cnn.py` | CNN baseline (TensorFlow) with per-class precision, recall and F1 |
| `train_knn.py`, `knn_demo_eval.py` | KNN baseline on raw pixels, and a check on new images |
| `transfer_learning/` | MobileNetV2 transfer learning and a deeper custom CNN |
| `segment_video_multiclass.py` | 5-class video overlay: flood, non-street, obstacle, pothole, street |
| `segment_video_street_pothole.py` | Street and pothole overlay |

## Usage

```bash
pip install -r requirements.txt
# expects data/dataset_split/<class>/{train,valid,test}; change it with DATASET_DIR
python train_cnn.py

# segmentation uses a Roboflow model; set ROBOFLOW_API_KEY first
VIDEO_INPUT=road.mp4 python segment_video_multiclass.py
```

The scripts in `transfer_learning/` expect `dataset/train/<class>` and `dataset/val/<class>`. Datasets and trained weights are not included.

## Author

**Trần Lê Trường Thịnh** ([@TLTT245](https://github.com/TLTT245))
