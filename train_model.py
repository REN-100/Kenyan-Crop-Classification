import os
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt

# 1. Dataset Preparation
np.random.seed(42)
tf.random.set_seed(42)

base_dir = "dataset"
classes = ['maize', 'beans', 'bananas']
phases = ['train', 'val']

# Colors to act as distinct features for our dummy crops
colors = {
    'maize': [200, 220, 50],  # Yellowish green
    'beans': [150, 75, 0],    # Brown
    'bananas': [255, 255, 0]  # Yellow
}

print("Generating dummy dataset...")
for phase in phases:
    for cls in classes:
        os.makedirs(os.path.join(base_dir, phase, cls), exist_ok=True)
        # Create 20 train images, 10 val images per class
        num_images = 30 if phase == 'train' else 10
        for i in range(num_images):
            # Create a 64x64 image with base color + noise
            base_col = colors[cls]
            img_data = np.zeros((64, 64, 3), dtype=np.uint8)
            noise = np.random.randint(-30, 30, (64, 64, 3))
            
            for c in range(3):
                img_data[:,:,c] = np.clip(base_col[c] + noise[:,:,c], 0, 255)
            
            img = Image.fromarray(img_data)
            img.save(os.path.join(base_dir, phase, cls, f"{cls}_{i}.jpg"))

print("Dataset generated successfully.")

# 2. Data Augmentation and Generators
print("Applying data augmentation...")
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    zoom_range=0.2
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    os.path.join(base_dir, 'train'),
    target_size=(64, 64),
    batch_size=8,
    class_mode='categorical'
)

val_generator = val_datagen.flow_from_directory(
    os.path.join(base_dir, 'val'),
    target_size=(64, 64),
    batch_size=8,
    class_mode='categorical'
)

# 3. Model Building using ResNet50
print("Building the model...")
base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(64, 64, 3))

# Freezing base layers
for layer in base_model.layers:
    layer.trainable = False

# Adding custom classification head
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
predictions = Dense(3, activation='softmax')(x) # 3 classes

model = Model(inputs=base_model.input, outputs=predictions)

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# 4. Training
print("Training the model...")
history = model.fit(
    train_generator,
    epochs=10,
    validation_data=val_generator
)

# Evaluate
loss, accuracy = model.evaluate(val_generator)
print(f"Validation Accuracy: {accuracy * 100:.2f}%")

with open("eval_results.txt", "w") as f:
    f.write(f"{accuracy * 100:.2f}")

# 5. Plotting Curves
plt.figure(figsize=(12, 5))

# Accuracy plot
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy', marker='o')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy', marker='o')
plt.title('Model Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

# Loss plot
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss', marker='o')
plt.plot(history.history['val_loss'], label='Validation Loss', marker='o')
plt.title('Model Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("training_curves.png", dpi=300)
print("Plots saved as training_curves.png")

