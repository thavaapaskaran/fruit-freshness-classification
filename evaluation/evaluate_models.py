import os
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Dataset and model paths
DATASET_DIR = "/mnt/d/thava/Desktop/class stuff/UNIMAP/sem 7/AI/archive/dataset"

TEST_DIR = os.path.join(DATASET_DIR, "test")

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(PROJECT_DIR, "models")

RESULT_DIR = os.path.join(PROJECT_DIR, "evaluation", "results")
os.makedirs(RESULT_DIR, exist_ok=True)

# Configuration
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16

CLASS_NAMES = [
    "freshapples",
    "freshbanana",
    "freshoranges",
    "rottenapples",
    "rottenbanana",
    "rottenoranges"
]

# Load test dataset
test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_names=CLASS_NAMES,
    label_mode="categorical",
    shuffle=False
)

test_ds = test_ds.prefetch(tf.data.AUTOTUNE)

# Model paths
MODEL_PATHS = {
    "Custom CNN": "custom_cnn_final.keras",
    "MobileNetV2": "mobilenetv2_best.keras",
    "ResNet50": "resnet50_best.keras"
}

# Actual labels
y_true = np.concatenate([
    np.argmax(labels.numpy(), axis=1)
    for images, labels in test_ds
])

# Evaluate each model
comparison_results = []

for model_name, model_file in MODEL_PATHS.items():

    print(f"\nEvaluating {model_name}...")

    model_path = os.path.join(MODEL_DIR, model_file)
    model = tf.keras.models.load_model(model_path)

    # Model predictions
    y_prob = model.predict(test_ds, verbose=1)
    y_pred = np.argmax(y_prob, axis=1)

    # Classification report
    print(f"\n{model_name} Classification Report")

    report = classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        digits=4
    )

    print(report)

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(9, 7))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES
    )

    plt.title(f"{model_name} Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.xticks(rotation=45)
    plt.tight_layout()

    safe_name = model_name.lower().replace(" ", "_")

    plt.savefig(
        os.path.join(RESULT_DIR, f"{safe_name}_confusion_matrix.png"),
        dpi=300
    )

    plt.close()

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true, y_pred, average="macro"
    )

    recall = recall_score(
        y_true, y_pred, average="macro"
    )

    f1 = f1_score(
        y_true, y_pred, average="macro"
    )

    comparison_results.append({
        "Model": model_name,
        "Test Accuracy (%)": accuracy * 100,
        "Macro Precision (%)": precision * 100,
        "Macro Recall (%)": recall * 100,
        "Macro F1-score (%)": f1 * 100
    })

    # Save classification report
    with open(
        os.path.join(RESULT_DIR, f"{safe_name}_report.txt"),
        "w"
    ) as file:
        file.write(report)

# Display model comparison
print("\nFINAL MODEL COMPARISON")

for result in comparison_results:
    print(result)

print("\nEvaluation completed successfully.")
print("Results saved in:", RESULT_DIR)
