import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout, Input, RandomFlip, RandomRotation, RandomZoom
from tensorflow.keras.models import Model
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import classification_report, confusion_matrix

# ==========================================
# 1. DIRECTORY & DATASET CONFIGURATION
# ==========================================
TRAIN_DIR = 'data/Training' if os.path.exists('data/Training') else 'Training'
TEST_DIR = 'data/Testing' if os.path.exists('data/Testing') else 'Testing'

IMG_SIZE = 224
MAX_TRAIN_PER_CLASS = 1400  # Loads 1,400 per class (5,600 total)
MAX_TEST_PER_CLASS = 400    # Loads 400 per class (1,600 total)

if not os.path.exists(TRAIN_DIR):
    raise FileNotFoundError(f"Directory '{TRAIN_DIR}' not found. Please ensure your dataset folders are placed in project root.")

categories = sorted([
    cat for cat in os.listdir(TRAIN_DIR) 
    if os.path.isdir(os.path.join(TRAIN_DIR, cat)) and not cat.startswith('.')
])

np.save('categories.npy', np.array(categories))

print("\n" + "="*60)
print(f"  TRAINING MOBILENETV2 ON FULL DATASET ({MAX_TRAIN_PER_CLASS*4} Train / {MAX_TEST_PER_CLASS*4} Test)")
print("="*60)

# ==========================================
# 2. DATA LOADING & PREPROCESSING PIPELINE
# ==========================================
def load_dataset_from_folder(folder_path, max_per_class):
    data, labels = [], []
    for class_num, category in enumerate(categories):
        path = os.path.join(folder_path, category)
        count = 0
        if not os.path.exists(path): 
            continue
            
        print(f"[INFO] Loading {category} from {folder_path}...")
        for img_name in os.listdir(path):
            if count >= max_per_class: 
                break
            try:
                img_path = os.path.join(path, img_name)
                img = cv2.imread(img_path)
                if img is None: 
                    continue
                
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.GaussianBlur(img, (3, 3), 0)
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                
                data.append(img)
                labels.append(class_num)
                count += 1
            except Exception: 
                pass
                
        print(f"       -> Loaded {count} images for '{category}'")
                
    X = np.array(data, dtype=np.float32) / 255.0
    y = to_categorical(np.array(labels), num_classes=len(categories))
    return X, y

X_train, y_train = load_dataset_from_folder(TRAIN_DIR, MAX_TRAIN_PER_CLASS)
X_test, y_test = load_dataset_from_folder(TEST_DIR, MAX_TEST_PER_CLASS)

print(f"\n[DATA SUMMARY] Training Tensor Shape: {X_train.shape}")
print(f"[DATA SUMMARY] Testing Tensor Shape : {X_test.shape}\n")

# ==========================================
# 3. DATA AUGMENTATION LAYERS
# ==========================================
data_augmentation = tf.keras.Sequential([
    RandomFlip("horizontal"),
    RandomRotation(0.1),
    RandomZoom(0.1),
], name="data_augmentation")

# ==========================================
# 4. MOBILENETV2 ARCHITECTURE CONSTRUCTION
# ==========================================
inputs = Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = data_augmentation(inputs)

base_model = MobileNetV2(weights='imagenet', include_top=False, input_tensor=x)

base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.3)(x)
outputs = Dense(len(categories), activation='softmax')(x)

model = Model(inputs=inputs, outputs=outputs, name="MobileNetV2_Full_Dataset")

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ==========================================
# 5. MODEL TRAINING
# ==========================================
print("\n[INFO] Starting Deep Learning Training Phase (2 Epochs)...")
history = model.fit(
    X_train, y_train, 
    epochs=2, 
    batch_size=32, 
    validation_data=(X_test, y_test)
)

model.save('brain_tumor_model.h5')
print("\n[SUCCESS] Model successfully saved to 'brain_tumor_model.h5'")

# ==========================================
# 6. EVALUATION METRICS & VISUAL PLOTS
# ==========================================
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)

print("\n" + "="*60)
print(f">> Final Test Loss     : {test_loss:.4f}")
print(f">> Final Test Accuracy : {test_accuracy * 100:.2f}%")
print("="*60 + "\n")

y_pred = model.predict(X_test, verbose=0)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true_classes = np.argmax(y_test, axis=1)

print("--- Detailed Classification Report ---")
print(classification_report(y_true_classes, y_pred_classes, target_names=categories))

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy', marker='o')
plt.plot(history.history['val_accuracy'], label='Test Accuracy', marker='s')
plt.title('Training vs Testing Accuracy (Full Dataset)')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss', marker='o')
plt.plot(history.history['val_loss'], label='Test Loss', marker='s')
plt.title('Training vs Testing Loss (Full Dataset)')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('model_accuracy_loss.png')

cm = confusion_matrix(y_true_classes, y_pred_classes)
plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=categories, yticklabels=categories)
plt.title('Confusion Matrix (1,600 Full Test Set)')
plt.xlabel('Predicted Category')
plt.ylabel('True Ground Truth')
plt.tight_layout()
plt.savefig('confusion_matrix.png')

print("="*60)
print("[SUCCESS] Training Complete. All Plots & Metrics Saved.")
print("=======================================================\n")