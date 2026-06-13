
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import confusion_matrix, classification_report
from tkinter import Tk
from tkinter.filedialog import askopenfilename
from PIL import Image
import matplotlib.pyplot as plt

DATASET_PATH = r"D:\Brain_Tumor"
TRAIN_PATH = os.path.join(DATASET_PATH, "Training")
TEST_PATH = os.path.join(DATASET_PATH, "Testing")

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 20
MODEL_FILE = "Brain_Tumor_CNN_Model.h5"

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(rescale=1./255)

train_data = train_datagen.flow_from_directory(
    TRAIN_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

test_data = test_datagen.flow_from_directory(
    TEST_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

num_classes = len(train_data.class_indices)

def build_model():
    model = Sequential([
        Conv2D(32,(3,3),activation='relu',input_shape=(128,128,3)),
        MaxPooling2D(2,2),
        Conv2D(64,(3,3),activation='relu'),
        MaxPooling2D(2,2),
        Conv2D(128,(3,3),activation='relu'),
        MaxPooling2D(2,2),
        Flatten(),
        Dense(128,activation='relu'),
        Dropout(0.5),
        Dense(num_classes,activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

if os.path.exists(MODEL_FILE):
    print("Loading saved model...")
    model = load_model(MODEL_FILE)
else:
    print("Training model...")

    model = build_model()

    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True
    )

    model.fit(
        train_data,
        validation_data=test_data,
        epochs=EPOCHS,
        callbacks=[early_stop]
    )

    model.save(MODEL_FILE)
    print("Model saved successfully.")

loss, acc = model.evaluate(test_data)
print(f"\nTest Accuracy: {acc*100:.2f}%")

pred = model.predict(test_data)
y_pred = np.argmax(pred, axis=1)
y_true = test_data.classes

print("\nConfusion Matrix:\n")
print(confusion_matrix(y_true, y_pred))

print("\nClassification Report:\n")
print(classification_report(
    y_true,
    y_pred,
    target_names=list(train_data.class_indices.keys())
))

print("\nSelect MRI Image For Prediction")

Tk().withdraw()

image_path = askopenfilename(
    title="Select MRI Image",
    filetypes=[("Images","*.jpg *.jpeg *.png *.bmp")]
)

if image_path:

    img = Image.open(image_path)
    display_img = img.copy()

    img = img.resize((128,128))

    img_array = np.array(img)

    if len(img_array.shape) == 2:
        img_array = np.stack((img_array,)*3, axis=-1)

    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)

    predicted_class = np.argmax(prediction)
    confidence = np.max(prediction) * 100

    class_names = list(train_data.class_indices.keys())
    tumor_type = class_names[predicted_class]

    print("\nPrediction Result")
    print("Tumor Type :", tumor_type)
    print("Confidence :", round(confidence,2), "%")

    plt.imshow(display_img)
    plt.axis("off")
    plt.title(
        f"{tumor_type}\nConfidence: {confidence:.2f}%"
    )
    plt.show()

else:
    print("No image selected.")
