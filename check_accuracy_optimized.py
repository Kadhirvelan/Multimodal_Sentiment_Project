import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import load_model

# LOAD MODEL (FIXED NAME)
model = load_model("emotion_model_optimized.h5", compile=False)

print("Model loaded successfully!")

# COMPILE MODEL
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# LOAD TEST DATA
test_dir = "dataset/test"

IMG_SIZE = 48
BATCH_SIZE = 32

test_datagen = ImageDataGenerator(rescale=1./255)

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    color_mode="grayscale",
    class_mode="categorical",
    shuffle=False
)

# EVALUATE MODEL
loss, accuracy = model.evaluate(test_generator)

print("\nTest Accuracy:", accuracy * 100, "%")
print("Test Loss:", loss)
