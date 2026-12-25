import numpy as np
from tensorflow.keras.utils import load_img, img_to_array


def predict_image(model, image_path):
    imagen =  load_img(
    image_path,
    target_size=(224, 224),
    color_mode="grayscale")
    imagen = img_to_array(imagen)
    imagen = imagen/255.0
    imagen = np.expand_dims(imagen, axis=0)
    prediction = model.predict(imagen)
    class_names = ["Jerry", "Tom"]
    class_index = np.argmax(prediction[0])
    class_name = class_names[class_index]
    confidence = float(prediction[0][class_index])

    return {
        "class": class_name,
        "confidence": confidence
    }