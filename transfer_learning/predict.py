import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model

# Thứ tự lớp PHẢI giống như train_data.class_indices đã in ra
classes = ["damagedstreet", "floodedstreet", "goodstreet"]  # sửa theo output của bạn !!!

model = load_model("road_custom_cnn.h5")

def predict(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img = image.img_to_array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    preds = model.predict(img)
    index = np.argmax(preds)

    print("Ảnh thuộc loại:", classes[index])
    print("Tỉ lệ:", preds)

if __name__ == "__main__":
    import sys
    predict(sys.argv[1])
