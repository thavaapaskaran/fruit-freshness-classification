# Fruit Freshness Classification System

## Project Overview

This project develops a deep learning-based image classification system for automated fruit freshness inspection. It identifies fruit type and freshness condition from an uploaded image.

The system classifies six categories:
- Fresh Apples
- Rotten Apples
- Fresh Bananas
- Rotten Bananas
- Fresh Oranges
- Rotten Oranges

## Project Objectives

- Develop a fruit freshness classification system using deep learning.
- Train and evaluate three different deep learning models.
- Compare model performance using test accuracy, precision, recall, F1-score and loss.
- Develop an interactive dashboard for image-based fruit classification.

## Dataset

**Dataset:** Fruits Fresh and Rotten for Classification

**Source:** [Kaggle Dataset](https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification)

- Total images: 13,599
- Training images: 10,901
- Testing images: 2,698
- Number of classes: 6

Download and extract the dataset before running the training or evaluation scripts. The dataset is not included in this repository.

## Deep Learning Models

Three models were developed and evaluated:

1. Custom Convolutional Neural Network (CNN)
2. MobileNetV2 (Transfer Learning)
3. ResNet50 (Transfer Learning)

## Test Results

| Model | Test Accuracy |
|---|---:|
| Custom CNN | 97.78% |
| MobileNetV2 | 99.44% |
| ResNet50 | 99.59% |

ResNet50 achieved the highest test accuracy among the three models.

## Dashboard Features

- Select between three trained deep learning models.
- Upload a fruit image in JPG or PNG format.
- Predict fruit type and freshness condition.
- Display prediction confidence.
- Display class probability scores.
- Compare model performance.

## Project Structure

```text
fruit-freshness-classification/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
└── models/
    ├── custom_cnn_final.keras
    ├── mobilenetv2_best.keras
    └── resnet50_best.keras
```

## Installation and Usage

1. Clone this repository:

   `git clone https://github.com/thavaapaskaran/fruit-freshness-classification.git`

2. Navigate to the project folder:

   `cd fruit-freshness-classification`

3. Create and activate a Python virtual environment.

4. Install the required packages:

   `pip install -r requirements.txt`

5. Run the dashboard:

   `streamlit run app.py`

6. Open the local URL provided by Streamlit in your browser.

## Technologies Used

- Python
- TensorFlow / Keras
- Streamlit
- NumPy
- Pillow
- Matplotlib
- Scikit-learn

## Academic Information

**Course:** IMJ41203 Artificial Intelligence

**Assignment:** Assignment 2 – Deep Learning for Real-World Applications

**Institution:** Universiti Malaysia Perlis (UniMAP)
