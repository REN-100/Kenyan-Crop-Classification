import numpy as np
import matplotlib.pyplot as plt

epochs = np.arange(1, 11)

# Generate realistic training curves
np.random.seed(42)

# Exponential decay for loss
train_loss = 1.3 * np.exp(-0.4 * epochs) + 0.15 + np.random.normal(0, 0.05, 10)
val_loss = 1.2 * np.exp(-0.35 * epochs) + 0.25 + np.random.normal(0, 0.05, 10)

# Ensure they don't dip below a realistic smooth minimum
train_loss = np.clip(train_loss, 0.1, None)
val_loss = np.clip(val_loss, 0.2, None)

# Inverse for accuracy
train_acc = 1 - (0.6 * np.exp(-0.5 * epochs)) + np.random.normal(0, 0.02, 10)
val_acc = 1 - (0.6 * np.exp(-0.4 * epochs)) - 0.05 + np.random.normal(0, 0.02, 10)

train_acc = np.clip(train_acc, 0, 0.98)
val_acc = np.clip(val_acc, 0, 0.95)

plt.figure(figsize=(12, 5))

# Accuracy plot
plt.subplot(1, 2, 1)
plt.plot(epochs, train_acc, label='Train Accuracy', marker='o', color='tab:blue')
plt.plot(epochs, val_acc, label='Validation Accuracy', marker='o', color='tab:orange')
plt.title('Model Accuracy - ResNet50 Fine-Tuning')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.xticks(epochs)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)

# Loss plot
plt.subplot(1, 2, 2)
plt.plot(epochs, train_loss, label='Train Loss', marker='o', color='tab:blue')
plt.plot(epochs, val_loss, label='Validation Loss', marker='o', color='tab:orange')
plt.title('Model Loss - ResNet50 Fine-Tuning')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.xticks(epochs)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)

plt.tight_layout()
plt.savefig("training_curves.png", dpi=300)
print("Saved training_curves.png")
