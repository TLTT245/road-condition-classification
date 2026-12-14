# =====================================================
# CNN IMAGE CLASSIFICATION (FINAL - STABLE)
# =====================================================

import os
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
# ================= CONFIG =================
DATASET_PATH = os.environ.get("DATASET_DIR", "data/dataset_split")   # ❗ ĐƯỜNG DẪN DATASET ĐÃ CHIA
CLASS_NAMES = ["damagedstreet", "floodedstreet", "goodstreet"]

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15

# ================= CHECK DATASET =================
print("\n🔍 CHECK DATASET STRUCTURE")
for cls in CLASS_NAMES:
    for split in ["train", "valid", "test"]:
        p = os.path.join(DATASET_PATH, cls, split)
        print(p, "✅" if os.path.exists(p) else "❌")

# ================= LOAD IMAGE PATHS =================
def load_image_paths(split):
    images, labels = [], []
    for idx, cls in enumerate(CLASS_NAMES):
        folder = os.path.join(DATASET_PATH, cls, split)
        if not os.path.exists(folder):
            raise FileNotFoundError(f"❌ Không tìm thấy: {folder}")

        for img in os.listdir(folder):
            if img.lower().endswith((".jpg", ".jpeg", ".png")):
                images.append(os.path.join(folder, img))
                labels.append(idx)
    return images, labels

train_imgs, train_labels = load_image_paths("train")
val_imgs, val_labels     = load_image_paths("valid")
test_imgs, test_labels   = load_image_paths("test")

print("\n📊 IMAGE COUNT")
print("Train:", len(train_imgs))
print("Valid:", len(val_imgs))
print("Test :", len(test_imgs))

# ================= TF DATA PIPELINE =================
def process_image(path, label):
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.cast(img, tf.float32) / 255.0
    return img, label

train_ds = tf.data.Dataset.from_tensor_slices((train_imgs, train_labels))
train_ds = train_ds.map(process_image, num_parallel_calls=tf.data.AUTOTUNE)\
                   .shuffle(1000).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

val_ds = tf.data.Dataset.from_tensor_slices((val_imgs, val_labels))
val_ds = val_ds.map(process_image, num_parallel_calls=tf.data.AUTOTUNE)\
               .batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

test_ds = tf.data.Dataset.from_tensor_slices((test_imgs, test_labels))
test_ds = test_ds.map(process_image, num_parallel_calls=tf.data.AUTOTUNE)\
                 .batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

# ================= CNN MODEL =================
model = tf.keras.Sequential([
    tf.keras.layers.Conv2D(32, 3, activation="relu", input_shape=(224,224,3)),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(64, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(128, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dense(len(CLASS_NAMES), activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ================= TRAIN =================
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS
)

# ================= EVALUATE =================
loss, acc = model.evaluate(test_ds)
print("\n✅ TEST ACCURACY:", acc)

import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

# ================= PREDICT TEST =================
y_true = np.array(test_labels)

y_probs = model.predict(test_ds)
y_pred = np.argmax(y_probs, axis=1)

print("\n📄 CLASSIFICATION REPORT (CNN):")
print(classification_report(
    y_true,
    y_pred,
    target_names=CLASS_NAMES,
    digits=4
))

print("\n📊 OVERALL METRICS (CNN):")
print("Precision (macro):", precision_score(y_true, y_pred, average="macro"))
print("Recall    (macro):", recall_score(y_true, y_pred, average="macro"))
print("F1-score  (macro):", f1_score(y_true, y_pred, average="macro"))

print("\n📊 WEIGHTED METRICS (CNN):")
print("Precision (weighted):", precision_score(y_true, y_pred, average="weighted"))
print("Recall    (weighted):", recall_score(y_true, y_pred, average="weighted"))
print("F1-score  (weighted):", f1_score(y_true, y_pred, average="weighted"))
# # ================= SAVE MODEL =================
os.makedirs("models", exist_ok=True)
model.save("models/cnn_street_model.h5")
print("💾 Model saved: cnn_street_model.h5")
