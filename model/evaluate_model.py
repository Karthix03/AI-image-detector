import tensorflow as tf
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from  keras.preprocessing.image import ImageDataGenerator

# Load model
model = tf.keras.models.load_model("model.h5")

# Prepare test data
datagen = ImageDataGenerator(rescale=1./255)

test_generator = datagen.flow_from_directory(
    "../dataset",
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary',
    shuffle=False
)

# Predict all images
predictions = model.predict(test_generator)
predicted_classes = (predictions > 0.5).astype(int)

true_classes = test_generator.classes
class_labels = list(test_generator.class_indices.keys())

print("\nClass Labels:", class_labels)

print("\nConfusion Matrix:")
print(confusion_matrix(true_classes, predicted_classes))

print("\nClassification Report:")
print(classification_report(true_classes, predicted_classes, target_names=class_labels))
