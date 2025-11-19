# train_cxr_multitask.py
import os
import sys
import tensorflow as tf
import numpy as np
from tensorflow.keras import layers, models, callbacks, optimizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import cv2
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------
# Config / CLI
# -----------------------
data_dir = sys.argv[1]  # path passed by user
train_dir = os.path.join(data_dir, "train")
test_dir  = os.path.join(data_dir, "test")

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
NUM_CLASSES = 3
CLASS_NAMES = ["COVID19", "NORMAL", "PNEUMONIA"]
EPOCHS = 10
OUTPUT_DIR = "outputs_cxr"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------
# Data loaders (your code)
# -----------------------
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    fill_mode='nearest'
)
test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True
)

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

print("Class indices from training generator:", train_generator.class_indices)

# Build severity mapping using class names (proxy)
# Ensure mapping follows the same class index order from generator
# We expect class names in folders to match keys of train_generator.class_indices
# Desired mapping: COVID19 -> 1.0, PNEUMONIA -> 0.6, NORMAL -> 0.0
severity_proxy = {}
for name, idx in train_generator.class_indices.items():
    if name.lower().startswith("covid"):
        severity_proxy[idx] = 1.0
    elif name.lower().startswith("pneum"):
        severity_proxy[idx] = 0.6
    else:
        severity_proxy[idx] = 0.0
print("Severity proxy mapping (class_idx -> severity):", severity_proxy)

# -----------------------
# Helper: generator wrapper to produce multi-task outputs
# -----------------------
def multitask_wrapper(gen):
    """
    Wraps a Keras DirectoryIterator that yields (X, y_onehot)
    into a generator yielding (X, {"cls_out": y_onehot, "sev_out": severity})
    """
    while True:
        X, y = next(gen)
        # y is one-hot; find ints
        class_ids = np.argmax(y, axis=1)
        severity = np.array([severity_proxy[c] for c in class_ids], dtype=np.float32).reshape((-1,1))
        yield X, {"cls_out": y, "sev_out": severity}

# -----------------------
# Model building: multi-scale block + SE
# -----------------------
def se_block(inputs, reduction=8):
    channels = inputs.shape[-1]
    se = layers.GlobalAveragePooling2D()(inputs)
    se = layers.Dense(max(1, channels // reduction), activation="relu")(se)
    se = layers.Dense(channels, activation="sigmoid")(se)
    se = layers.Reshape((1,1,channels))(se)
    return layers.multiply([inputs, se])

def multi_scale_block(x, filters):
    p1 = layers.Conv2D(filters, (3,3), padding='same', activation='relu')(x)
    p2 = layers.Conv2D(filters, (5,5), padding='same', activation='relu')(x)
    p3 = layers.Conv2D(filters, (7,7), padding='same', activation='relu')(x)
    out = layers.Concatenate()([p1, p2, p3])
    out = layers.BatchNormalization()(out)
    out = layers.Activation('relu')(out)
    out = layers.MaxPooling2D((2,2))(out)
    out = se_block(out)
    return out

def build_model(input_shape=(128,128,3), base_filters=32, dropout_rate=0.2):
    inp = layers.Input(shape=input_shape)
    x = layers.Conv2D(base_filters, (3,3), padding='same', activation='relu')(inp)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2,2))(x)

    f = base_filters
    for i in range(3):  # 3 multi-scale stages
        x = multi_scale_block(x, f)
        f *= 2

    x = layers.GlobalAveragePooling2D()(x)
    shared = layers.Dense(512, activation='relu')(x)
    shared = layers.Dropout(dropout_rate)(shared)
    shared = layers.Dense(256, activation='relu')(shared)

    cls = layers.Dense(128, activation='relu')(shared)
    cls = layers.Dropout(dropout_rate)(cls)
    cls_out = layers.Dense(NUM_CLASSES, activation='softmax', name='cls_out')(cls)

    sev = layers.Dense(64, activation='relu')(shared)
    sev = layers.Dropout(dropout_rate)(sev)
    sev_out = layers.Dense(1, activation='sigmoid', name='sev_out')(sev)

    model = models.Model(inputs=inp, outputs=[cls_out, sev_out])
    return model

# -----------------------
# Loss: focal loss (stable)
# -----------------------
def focal_loss(alpha=0.25, gamma=2.0):
    def loss(y_true, y_pred):
        # y_true: one-hot, y_pred: prob (softmax)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        cross_entropy = - y_true * tf.math.log(y_pred)
        weight = alpha * tf.math.pow(1 - y_pred, gamma)
        loss_val = weight * cross_entropy
        return tf.reduce_sum(loss_val, axis=-1)
    return loss

# -----------------------
# Build, compile, callbacks
# -----------------------
model = build_model(input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
model.summary()

losses = {"cls_out": focal_loss(alpha=0.25, gamma=2.0), "sev_out": "mse"}
loss_weights = {"cls_out": 1.0, "sev_out": 0.5}
model.compile(optimizer=optimizers.Adam(1e-4), loss=losses, loss_weights=loss_weights,
              metrics={"cls_out": "accuracy", "sev_out": "mse"})

ckpt_path = os.path.join(OUTPUT_DIR, "best_model.h5")
checkpoint = callbacks.ModelCheckpoint(ckpt_path, monitor="val_cls_out_accuracy", mode="max", save_best_only=True)
earlystop  = callbacks.EarlyStopping(monitor="val_cls_out_accuracy", mode="max", patience=8, restore_best_weights=True)

# -----------------------
# Train
# -----------------------
steps_per_epoch = max(1, train_generator.samples // BATCH_SIZE)
val_steps = max(1, test_generator.samples // BATCH_SIZE)

train_gen_mt = multitask_wrapper(train_generator)
val_gen_mt = multitask_wrapper(test_generator)

history = model.fit(
    train_gen_mt,
    steps_per_epoch=steps_per_epoch,
    validation_data=val_gen_mt,
    validation_steps=val_steps,
    epochs=EPOCHS,
    callbacks=[checkpoint, earlystop],
    verbose=2
)

# save final model
model.save(os.path.join(OUTPUT_DIR, "final_model.h5"))

# -----------------------
# Grad-CAM: simple implementation
# -----------------------
def make_lung_mask(img_gray):
    """Quick approximate lung mask using Otsu threshold + morph ops (fast)"""
    img_u8 = (img_gray * 255).astype('uint8')
    _, th = cv2.threshold(img_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7,7))
    mask = cv2.morphologyEx((th>0).astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    return mask

def grad_cam(model, img_array, cls_index=None, layer_name=None):
    # img_array: (H,W,3) scaled 0..1
    if layer_name is None:
        # find last conv layer
        for l in reversed(model.layers):
            if isinstance(l, layers.Conv2D):
                layer_name = l.name
                break
    grad_model = tf.keras.models.Model([model.inputs], [model.get_layer(layer_name).output, model.get_layer('cls_out').output])
    img_tensor = np.expand_dims(img_array, axis=0)
    with tf.GradientTape() as tape:
        conv_outs, preds = grad_model(img_tensor)
        if cls_index is None:
            cls_index = np.argmax(preds[0])
        loss = preds[:, cls_index]
    grads = tape.gradient(loss, conv_outs)[0]  # (Hc, Wc, C)
    weights = tf.reduce_mean(grads, axis=(0,1)).numpy()  # global avg pooling
    cam = np.sum(conv_outs[0].numpy() * weights[None, None, :], axis=-1)
    cam = np.maximum(cam, 0)
    cam = cv2.resize(cam, (img_array.shape[1], img_array.shape[0]))
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam

# -----------------------
# Batch inference + export CSV + overlays
# -----------------------
def batch_infer_and_export(model, file_paths, out_csv, overlay_dir):
    os.makedirs(overlay_dir, exist_ok=True)
    rows = []
    for p in file_paths:
        img = cv2.imread(p)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img, IMG_SIZE)
        img_norm = img_resized.astype(np.float32) / 255.0
        preds, sev = model.predict(np.expand_dims(img_norm, axis=0))
        probs = preds[0]
        pred_idx = int(np.argmax(probs))
        severity = float(sev[0,0])
        # Grad-CAM
        cam = grad_cam(model, img_norm, cls_index=pred_idx)
        # mask to lungs
        gray = cv2.cvtColor(img_resized, cv2.COLOR_RGB2GRAY) / 255.0
        mask = make_lung_mask(gray)
        mask_res = cv2.resize(mask.astype(np.float32), (cam.shape[1], cam.shape[0]))
        cam = cam * mask_res
        if cam.max() > 0:
            cam = cam / cam.max()
        heat = plt.cm.jet(cam)[:,:,:3]
        overlay = 0.6 * img_norm + 0.4 * heat
        overlay = np.clip(overlay,0,1)
        out_name = os.path.join(overlay_dir, os.path.basename(p)+".overlay.png")
        plt.imsave(out_name, overlay)
        row = {
            "file": p,
            "pred_label": list(train_generator.class_indices.keys())[list(train_generator.class_indices.values()).index(pred_idx)],
            "severity": severity,
            "prob_COVID19": float(probs[ train_generator.class_indices.get('COVID19', 0) ]) if 'COVID19' in train_generator.class_indices else None,
            "prob_NORMAL": float(probs[ train_generator.class_indices.get('NORMAL', 1) ]) if 'NORMAL' in train_generator.class_indices else None,
            "prob_PNEUMONIA": float(probs[ train_generator.class_indices.get('PNEUMONIA', 2) ]) if 'PNEUMONIA' in train_generator.class_indices else None,
            "overlay": out_name
        }
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print("Wrote", out_csv)

# run batch inference on test set files (list from test_generator)
test_files = []
for root, _, files in os.walk(test_dir):
    for f in files:
        if f.lower().endswith(('.jpg','.jpeg','.png','.tif')):
            test_files.append(os.path.join(root, f))

batch_infer_and_export(model, test_files, out_csv=os.path.join(OUTPUT_DIR,"predictions.csv"),
                       overlay_dir=os.path.join(OUTPUT_DIR,"overlays"))

# -----------------------
# Quick evaluation (classification metrics)
# -----------------------
# Build arrays of ground truth and predictions from test_generator
y_true = []
y_pred = []
test_steps = int(np.ceil(test_generator.samples / BATCH_SIZE))
test_generator.reset()
for i in range(test_steps):
    Xb, yb = next(test_generator)
    preds, _ = model.predict(Xb)
    y_true.append(np.argmax(yb, axis=1))
    y_pred.append(np.argmax(preds, axis=1))
y_true = np.concatenate(y_true)
y_pred = np.concatenate(y_pred)

from sklearn.metrics import classification_report, confusion_matrix
print("Classification report:\n", classification_report(y_true, y_pred, target_names=list(train_generator.class_indices.keys())))
print("Confusion matrix:\n", confusion_matrix(y_true, y_pred))
