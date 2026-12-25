import os
import zipfile
from pathlib import Path
import numpy as np
import string
import tensorflow as tf
import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import regularizers
from tensorflow.keras.callbacks import Callback


#Descomprimir Dataset en la  carpeta dataset
BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
local_zip = PROJECT_DIR / "TomAndJerry.zip"
dataset_dir = PROJECT_DIR / "dataset"


zip_ref = zipfile.ZipFile(local_zip, "r")
zip_ref.extractall(dataset_dir)
zip_ref.close()

train_dir = dataset_dir / "Train"
test_dir = dataset_dir / "Test"

classes = ["Jerry", "Tom"]

#Crear generadores de datos para entrenamiento y validación
train_datagen = ImageDataGenerator(rescale = 1/255)
test_datagen = ImageDataGenerator(rescale = 1/255, validation_split= 0.4)
train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size = (224, 224),
    batch_size = 5,
    class_mode = "categorical",
    color_mode = "grayscale",
    subset = "training"
)

validation_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size = (224, 224),
    batch_size = 5,
    class_mode = "categorical",
    color_mode = "grayscale",
    subset = "validation"
)

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size = (224, 224),
    batch_size = 5,
    class_mode = "categorical",
    color_mode = "grayscale"
)

#Crear modelo de red neuronal convolucional para clasificar imágenes de Tom y Jerry
model_TomandJerry = tf.keras.models.Sequential([
              tf.keras.layers.Conv2D(75, (3,3), activation = "relu", input_shape= (224, 224, 1)),
              tf.keras.layers.MaxPool2D((2,2)),
              #tf.keras.layers.GlobalAveragePooling2D(),
              tf.keras.layers.Flatten(),
              tf.keras.layers.Dense(256, kernel_regularizer = regularizers.l2(1e-5), activation = "relu"),
              tf.keras.layers.Dropout(0.2),
              tf.keras.layers.Dense(128, kernel_regularizer= regularizers.l2(1e-5),activation = "relu"),
              tf.keras.layers.Dropout(0.2),
              tf.keras.layers.Dense(len(classes), activation = "softmax")
])
model_TomandJerry.summary()
model_TomandJerry.compile(optimizer= "adam", loss = "categorical_crossentropy", metrics = ["accuracy"])

#creacion  de  clase para detener el entrenamiento cuando se alcance una precisión de validación del 80%
class TrainingCallback(Callback):
  def on_epoch_end(self, epoch, logs = {}):
    if logs.get("val_accuracy") > 0.80:
      print("Lo logramos, nuestro modelo llego a 95%, detenemos el entrenamiento")
      self.model.stop_training = True

callback = TrainingCallback()

#entrenamiento del modelo con los generadores de datos y el callback para detener el entrenamiento cuando se alcance la precisión deseada
history_callback = model_TomandJerry.fit(
    train_generator,
    epochs = 20,
    callbacks = [callback],
    validation_data = validation_generator
)

Local_path_model = PROJECT_DIR / "model"
model_TomandJerry.save(Local_path_model / "model_callback.keras")