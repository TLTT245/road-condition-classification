import os
import cv2
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import load_model
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
# ================= CONFIG =================
DATASET_PATH = os.environ.get("DATASET_DIR", "data/dataset_split")
CLASS_NAMES = ["damagedstreet", "floodedstreet", "goodstreet"]

IMG_SIZE = (224, 224)
K = 5   # số hàng xóm

# ================= LOAD DATA =================
def load_images(split):
    X, y = [], []
    for label, cls in enumerate(CLASS_NAMES):
        folder = os.path.join(DATASET_PATH, cls, split)
        if not os.path.exists(folder):
            raise FileNotFoundError(f"❌ Không tìm thấy: {folder}")

        for img_name in os.listdir(folder):
            if img_name.lower().endswith((".jpg", ".png", ".jpeg")):
                img_path = os.path.join(folder, img_name)

                img = cv2.imread(img_path)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, IMG_SIZE)
                img = img / 255.0

                X.append(img.flatten())   # 🔥 flatten cho KNN
                y.append(label)

    return np.array(X), np.array(y)

print("\n📥 Loading dataset...")
X_train, y_train = load_images("train")
X_val, y_val     = load_images("valid")
X_test, y_test   = load_images("test")

print("Train:", X_train.shape)
print("Valid:", X_val.shape)
print("Test :", X_test.shape)

# ================= NORMALIZE =================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val   = scaler.transform(X_val)
X_test  = scaler.transform(X_test)

# ================= KNN MODEL =================
print("\n🚀 Training KNN...")
knn = KNeighborsClassifier(
    n_neighbors=K,
    metric="euclidean",
    weights="distance"
)

knn.fit(X_train, y_train)

# ================= VALIDATION =================
val_pred = knn.predict(X_val)
val_acc = accuracy_score(y_val, val_pred)
print("\n📊 VALID ACCURACY:", val_acc)

# ================= TEST =================
test_pred = knn.predict(X_test)
test_acc = accuracy_score(y_test, test_pred)

print("\n✅ TEST ACCURACY:", test_acc)
print("\n📄 CLASSIFICATION REPORT:")
print(classification_report(y_test, test_pred, target_names=CLASS_NAMES))

# =====================================================
# TEST KNN ON NEW FOLDER
# =====================================================

NEW_TEST_FOLDER = os.environ.get("DEMO_DIR", "data/demo")   # 👈 đổi đường dẫn tại đây

def load_new_test_data(folder_path):
    X, y = [], []

    for label, cls in enumerate(CLASS_NAMES):
        cls_folder = os.path.join(folder_path, cls)

        if not os.path.exists(cls_folder):
            print(f"⚠️ Bỏ qua (không tồn tại): {cls_folder}")
            continue

        for img_name in os.listdir(cls_folder):
            if img_name.lower().endswith((".jpg", ".png", ".jpeg")):
                img_path = os.path.join(cls_folder, img_name)

                img = cv2.imread(img_path)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, IMG_SIZE)
                img = img / 255.0

                X.append(img.flatten())
                y.append(label)

    return np.array(X), np.array(y)


print("\n📥 Loading NEW TEST DATA...")
X_new, y_new = load_new_test_data(NEW_TEST_FOLDER)

# Chuẩn hóa giống train
X_new = scaler.transform(X_new)

# ================= PREDICT =================
new_pred = knn.predict(X_new)

# ================= METRICS =================
total_images = len(y_new)
correct = np.sum(new_pred == y_new)
wrong = total_images - correct
accuracy = accuracy_score(y_new, new_pred)

print("\n================ NEW TEST RESULTS =================")
print(f"📸 Tổng số ảnh        : {total_images}")
print(f"✅ Dự đoán đúng       : {correct}")
print(f"❌ Dự đoán sai        : {wrong}")
print(f"🎯 Accuracy           : {accuracy:.4f}")

# ================= CLASSIFICATION REPORT =================
unique_labels = np.unique(y_new)
used_class_names = [CLASS_NAMES[i] for i in unique_labels]

print("\n📄 CLASSIFICATION REPORT (NEW TEST):")
print(classification_report(
    y_new,
    new_pred,
    labels=unique_labels,
    target_names=used_class_names
))

def show_predictions(knn, scaler, folder_path):
    print("\n🖼️ Showing predictions... (press any key to next, ESC to exit)")

    for true_label, cls in enumerate(CLASS_NAMES):
        cls_folder = os.path.join(folder_path, cls)

        if not os.path.exists(cls_folder):
            continue

        for img_name in os.listdir(cls_folder):
            if not img_name.lower().endswith((".jpg", ".png", ".jpeg")):
                continue

            img_path = os.path.join(cls_folder, img_name)

            # --- Load & preprocess ---
            img = cv2.imread(img_path)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_resized = cv2.resize(img_rgb, IMG_SIZE) / 255.0
            img_flat = img_resized.flatten().reshape(1, -1)
            img_flat = scaler.transform(img_flat)

            # --- Predict ---
            pred_label = knn.predict(img_flat)[0]

            true_name = CLASS_NAMES[true_label]
            pred_name = CLASS_NAMES[pred_label]

            correct = (true_label == pred_label)

            # --- Draw text ---
            display_img = img.copy()
            color = (0, 255, 0) if correct else (0, 0, 255)

            cv2.putText(
                display_img,
                f"GT: {true_name}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

            cv2.putText(
                display_img,
                f"PRED: {pred_name}",
                (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

            cv2.putText(
                display_img,
                "CORRECT" if correct else "WRONG",
                (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

            cv2.imshow("KNN Prediction", display_img)

            key = cv2.waitKey(0)
            if key == 27:  # ESC
                cv2.destroyAllWindows()
                return

    cv2.destroyAllWindows()


# ================= RUN VISUAL TEST =================
show_predictions(knn, scaler, NEW_TEST_FOLDER)

