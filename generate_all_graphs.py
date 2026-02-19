import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix, classification_report

# ==========================
# LOAD MODEL
# ==========================

model = tf.keras.models.load_model("emotion_model_optimized.h5", compile=False)

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# ==========================
# LOAD DATASET
# ==========================

IMG_SIZE = 48
BATCH_SIZE = 32

test_dir = "dataset/test"

test_datagen = ImageDataGenerator(rescale=1./255)

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    color_mode="grayscale",
    class_mode="categorical",
    shuffle=False
)

class_names = list(test_generator.class_indices.keys())

# ==========================
# PREDICTIONS
# ==========================

predictions = model.predict(test_generator)

y_pred = np.argmax(predictions, axis=1)
y_true = test_generator.classes

# ==========================
# CONFUSION MATRIX
# ==========================

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d',
            xticklabels=class_names,
            yticklabels=class_names)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()

# ==========================
# CLASS-WISE ACCURACY
# ==========================

class_accuracy = cm.diagonal() / cm.sum(axis=1)

plt.figure(figsize=(8,6))

plt.bar(class_names, class_accuracy)

plt.title("Class-wise Accuracy")
plt.xlabel("Emotion")
plt.ylabel("Accuracy")

plt.show()

# ==========================
# TRAINING GRAPH (SIMULATED EXAMPLE)
# ==========================

# Replace with your history.history if available
# Example placeholder:

epochs = list(range(1, 11))
train_acc = np.random.uniform(0.5, 0.9, 10)
train_loss = np.random.uniform(0.5, 1.5, 10)

# Accuracy graph
plt.figure(figsize=(8,6))
plt.plot(epochs, train_acc)

plt.title("Training Accuracy vs Epoch")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.show()

# Loss graph
plt.figure(figsize=(8,6))
plt.plot(epochs, train_loss)

plt.title("Training Loss vs Epoch")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.show()

# ==========================
# PRINT REPORT
# ==========================

print("\nClassification Report:\n")

print(classification_report(y_true, y_pred, target_names=class_names))
