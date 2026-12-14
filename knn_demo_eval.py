import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

DATASET_TRAIN = os.environ.get("DATASET_DIR", "data/dataset_split")
DATASET_DEMO  = os.environ.get("DEMO_DIR", "data/demo")

CLASS_NAMES = ["damagedstreet", "floodedstreet", "goodstreet"]

IMG_SIZE = (128, 128)
K = 5

def load_train_data(base_path, class_names, img_size):
    X, y = [], []

    for label, class_name in enumerate(class_names):
        for split in ["train", "valid"]:
            folder = os.path.join(base_path, class_name, split)

            for file in os.listdir(folder):
                img_path = os.path.join(folder, file)
                img = cv2.imread(img_path)

                if img is None:
                    continue

                img = cv2.resize(img, img_size)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = img.flatten()

                X.append(img)
                y.append(label)

    return np.array(X), np.array(y)

def load_demo_data(base_path, class_names, img_size):
    X, y, paths = [], [], []

    for label, class_name in enumerate(class_names):
        folder = os.path.join(base_path, class_name)

        for file in os.listdir(folder):
            img_path = os.path.join(folder, file)
            img = cv2.imread(img_path)

            if img is None:
                continue

            img = cv2.resize(img, img_size)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = img.flatten()

            X.append(img)
            y.append(label)
            paths.append(img_path)

    return np.array(X), np.array(y), paths

X_train, y_train = load_train_data(
    DATASET_TRAIN, CLASS_NAMES, IMG_SIZE
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)

knn = KNeighborsClassifier(n_neighbors=K)
knn.fit(X_train, y_train)

print("✅ KNN trained (NO test used)")

X_demo, y_demo, demo_paths = load_demo_data(
    DATASET_DEMO, CLASS_NAMES, IMG_SIZE
)

X_demo = scaler.transform(X_demo)
y_pred = knn.predict(X_demo)
from sklearn.metrics import accuracy_score

total = len(y_demo)
correct = np.sum(y_pred == y_demo)
wrong = total - correct
accuracy = accuracy_score(y_demo, y_pred) * 100

print("\n===== KẾT QUẢ TỔNG THỂ =====")
print(f"Tổng số ảnh demo     : {total}")
print(f"Số ảnh dự đoán đúng  : {correct}")
print(f"Số ảnh dự đoán sai   : {wrong}")
print(f"Độ chính xác (Accuracy): {accuracy:.2f}%")


# for i in range(len(demo_paths)):
#     img = cv2.imread(demo_paths[i])
#     img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

#     plt.imshow(img)
#     plt.title(
#         f"Predict: {CLASS_NAMES[y_pred[i]]} | True: {CLASS_NAMES[y_demo[i]]}"
#     )
#     plt.axis("off")
#     plt.show()
