import tensorflow as tf
from tensorflow.keras import datasets, layers, models
import matplotlib.pyplot as plt

# === Load data ===
(train_images, train_labels), (test_images, test_labels) = datasets.cifar10.load_data()
print("Original training size:", train_images.shape, train_labels.shape)

REDUCED_TRAIN_SIZE = 10000
train_images = train_images[:REDUCED_TRAIN_SIZE]
train_labels = train_labels[:REDUCED_TRAIN_SIZE]

train_images = train_images / 255.0
test_images = test_images / 255.0
print("New training size:", train_images.shape, train_labels.shape)

# === Model Builder & Experiment Runner ===
def build_and_train_model(dropout_rate, inpEpochs, results_log):
    if dropout_rate in results_log:
        print(f"[SKIP] Dropout {dropout_rate:.3f} already evaluated.")
        return results_log[dropout_rate]

    model = models.Sequential([
        layers.Conv2D(32, (3,3), activation=None, input_shape=(32,32,3)),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2,2)),
        layers.Dropout(dropout_rate),

        layers.Conv2D(64, (3,3), activation=None),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2,2)),
        layers.Dropout(dropout_rate),

        layers.Conv2D(64, (3,3), activation=None),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Flatten(),

        layers.Dense(64, activation='relu'),
        layers.Dropout(dropout_rate),
        layers.Dense(10)
    ])

    model.compile(optimizer='adam',
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=['accuracy'])

    history = model.fit(train_images, train_labels, epochs=inpEpochs,
                        validation_data=(test_images, test_labels),
                        verbose=0)

    final_acc = history.history['val_accuracy'][-1]
    results_log[dropout_rate] = final_acc  # store in results log

    return final_acc

# === Coarse Search ===
def coarse_search(start_value, results_log, step=0.05, max_dropout=0.7, inpEpochs=10):
    dropout = start_value
    best_acc = -1
    best_dropout = dropout

    print(f"\n--- COARSE SEARCH START @ {start_value:.2f} ---")
    while dropout <= max_dropout:
        acc = build_and_train_model(dropout, inpEpochs, results_log)
        print(f"dropout={dropout:.3f}, val_acc={acc:.4f}")

        if acc > best_acc:
            best_acc = acc
            best_dropout = dropout
            dropout += step
        else:
            break

    return best_dropout, best_acc

# === Build Final Model ===
def build_experimental_model(dropout_rate):
    model = models.Sequential([
        layers.Conv2D(32, (3,3), activation=None, input_shape=(32,32,3)),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2,2)),
        layers.Dropout(dropout_rate),

        layers.Conv2D(64, (3,3), activation=None),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2,2)),
        layers.Dropout(dropout_rate),

        layers.Conv2D(64, (3,3), activation=None),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Flatten(),

        layers.Dense(64, activation='relu'),
        layers.Dropout(dropout_rate),
        layers.Dense(10)
    ])

    model.compile(optimizer='adam',
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=['accuracy'])
    return model

# ---- Global experiment loop ----
all_results = {}  # store results for all epoch counts

for expEpochs in [5, 10]:
    print(f"\n==================== Running Experiment: {expEpochs} Epochs ====================")
    results_log = {}

    # --- Coarse search ---
    best_0, acc_0 = coarse_search(0.00, results_log, inpEpochs=expEpochs)
    best_10, acc_10 = coarse_search(0.10, results_log, inpEpochs=expEpochs)
    best_25, acc_25 = coarse_search(0.25, results_log, inpEpochs=expEpochs)

    # Pick global winner
    candidates = [(best_0, acc_0), (best_10, acc_10), (best_25, acc_25)]
    global_best_dropout, global_best_acc = max(candidates, key=lambda x: x[1])

    print("\n=== COARSE COMPLETE ===")
    print(f"Best coarse dropout = {global_best_dropout:.3f} (acc={global_best_acc:.4f})")

    # --- Fine search ---
    fine_steps = [0.01, 0.025, 0.04]
    fine_candidates = [global_best_dropout + s for s in fine_steps if (global_best_dropout + s) <= 0.7]

    print("\n--- FINE SEARCH ---")
    for d in fine_candidates:
        acc = build_and_train_model(d, expEpochs, results_log)
        print(f"dropout={d:.3f}, val_acc={acc:.4f}")
        if acc > global_best_acc:
            global_best_acc = acc
            global_best_dropout = d

    print("\n=== FINAL BEST ===")
    print(f"Best Dropout = {global_best_dropout:.3f}")
    print(f"Best Accuracy = {global_best_acc:.4f}")

    # ---- Store for global comparison ----
    all_results[expEpochs] = results_log.copy()

    # ---- Plot Results ----
    sorted_results = sorted(results_log.items(), key=lambda x: x[0])
    dropouts = [x[0] for x in sorted_results]
    accuracies = [x[1] for x in sorted_results]

    plt.figure(figsize=(8,5))
    plt.plot(dropouts, accuracies, marker='o')
    plt.title(f"Validation Accuracy vs Dropout Rate: {expEpochs} Epochs")
    plt.xlabel("Dropout Rate")
    plt.ylabel("Validation Accuracy")
    plt.grid(True)
    plt.show()

    # --- Train final best model ---
    exp_model = build_experimental_model(global_best_dropout)
    history = exp_model.fit(train_images, train_labels, epochs=expEpochs,
                            validation_data=(test_images, test_labels))

    # --- Evaluate ---
    test_loss, test_acc = exp_model.evaluate(test_images, test_labels, verbose=2)
    print(f"Experimental Test Accuracy ({expEpochs} epochs): {test_acc:.4f}")
