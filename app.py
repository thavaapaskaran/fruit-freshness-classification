
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os
import time

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Fruit Freshness AI",
    page_icon="🍎",
    layout="wide"
)

# --------------------------------------------------
# CONSTANTS
# --------------------------------------------------

CLASS_NAMES = [
    "Fresh Apples",
    "Fresh Bananas",
    "Fresh Oranges",
    "Rotten Apples",
    "Rotten Bananas",
    "Rotten Oranges"
]

MODEL_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "models"
)

MODEL_PATHS = {
    "Custom CNN": f"{MODEL_DIR}/custom_cnn_final.keras",
    "MobileNetV2": f"{MODEL_DIR}/mobilenetv2_best.keras",
    "ResNet50": f"{MODEL_DIR}/resnet50_best.keras"
}

MODEL_ACCURACY = {
    "Custom CNN": 97.78,
    "MobileNetV2": 99.44,
    "ResNet50": 99.59
}

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_model(model_path):
    return tf.keras.models.load_model(model_path)

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("🍎 Fruit Freshness AI")
st.sidebar.caption("Deep Learning Classification System")

page = st.sidebar.radio(
    "Navigation",
    ["Dashboard Overview", "Fruit Classifier", "Model Comparison"]
)

st.sidebar.divider()

st.sidebar.info(
    "IMJ41203 Artificial Intelligence\n\n"
    "Deep Learning for Real-World Applications"
)

# --------------------------------------------------
# DASHBOARD OVERVIEW
# --------------------------------------------------

if page == "Dashboard Overview":

    st.title("🍎 Fruit Freshness Classification")

    st.write(
        "An AI-powered system for automated fruit quality "
        "inspection using deep learning."
    )

    st.divider()

    st.subheader("Model Performance Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Custom CNN", "97.78%")
    col2.metric("MobileNetV2", "99.44%")
    col3.metric("ResNet50", "99.59%")

    st.divider()

    st.subheader("About This Project")

    st.write(
        "This project develops a deep learning-based image "
        "classification system to identify fruit types and "
        "freshness conditions."
    )

    st.write("**Fruit categories supported:**")

    st.write(
        "- Fresh Apples\n"
        "- Rotten Apples\n"
        "- Fresh Bananas\n"
        "- Rotten Bananas\n"
        "- Fresh Oranges\n"
        "- Rotten Oranges"
    )

    st.subheader("Deep Learning Models")

    st.write(
        "Three models are implemented and evaluated:"
    )

    st.markdown(
        "**1. Custom CNN** – A convolutional neural network "
        "developed from scratch.\n\n"
        "**2. MobileNetV2** – A lightweight pretrained "
        "transfer learning model.\n\n"
        "**3. ResNet50** – A deep residual network using "
        "pretrained ImageNet weights."
    )

    st.success(
        "ResNet50 achieved the highest test accuracy "
        "of 99.59%."
    )

# --------------------------------------------------
# FRUIT CLASSIFIER
# --------------------------------------------------

elif page == "Fruit Classifier":

    st.title("🔍 Fruit Freshness Classifier")

    st.write(
        "Upload a fruit image and select a deep learning "
        "model to perform classification."
    )

    st.divider()

    selected_model = st.selectbox(
        "Select Deep Learning Model",
        ["ResNet50", "MobileNetV2", "Custom CNN"]
    )

    uploaded_file = st.file_uploader(
        "Upload Fruit Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        col1, col2 = st.columns(2)

        with col1:
            st.image(
                image,
                caption="Uploaded Fruit Image",
                use_container_width=True
            )

        with col2:

            st.subheader("Classification")

            st.write(f"**Selected Model:** {selected_model}")

            if st.button("Classify Fruit", type="primary"):

                model_path = MODEL_PATHS[selected_model]

                if not os.path.exists(model_path):

                    st.error(
                        f"Model file not found: {model_path}"
                    )

                else:

                    try:

                        with st.spinner("Analyzing fruit image..."):

                            model = load_model(model_path)

                            resized_image = image.resize((224, 224))

                            image_array = np.array(resized_image)

                            image_array = np.expand_dims(
                                image_array,
                                axis=0
                            )

                            # Measure model inference time
                            start_time = time.perf_counter()

                            predictions = model.predict(
                                image_array,
                                verbose=0
                            )

                            end_time = time.perf_counter()

                            inference_time = (
                                end_time - start_time
                            ) * 1000

                            predicted_index = np.argmax(
                                predictions[0]
                            )

                            confidence = float(
                                predictions[0][predicted_index]
                            )

                            predicted_class = CLASS_NAMES[
                                predicted_index
                            ]

                            freshness = (
                                "Fresh"
                                if predicted_class.startswith("Fresh")
                                else "Rotten"
                            )

                            fruit_type = predicted_class.split(
                                " ", 1
                            )[1]

                        # Display classification results
                        st.success("Classification completed!")

                        st.subheader("Prediction Result")

                        st.write(f"**Fruit Type:** {fruit_type}")
                        st.write(f"**Freshness:** {freshness}")
                        st.write(f"**Predicted Class:** {predicted_class}")

                        # Display confidence and inference time
                        metric1, metric2 = st.columns(2)

                        metric1.metric(
                            "Prediction Confidence",
                            f"{confidence * 100:.2f}%"
                        )

                        metric2.metric(
                            "Inference Time",
                            f"{inference_time:.2f} ms"
                        )

                        if freshness == "Fresh":
                            st.success(
                                "The fruit is classified as FRESH."
                            )
                        else:
                            st.error(
                                "The fruit is classified as ROTTEN."
                            )

                        st.caption(
                            "Inference time measures model prediction "
                            "only. Model loading and image preparation "
                            "are excluded."
                        )

                        st.subheader("Class Probabilities")

                        probability_data = {
                            CLASS_NAMES[i]: float(predictions[0][i])
                            for i in range(len(CLASS_NAMES))
                        }

                        st.bar_chart(probability_data)

                    except Exception as e:

                        st.error(
                            f"An error occurred during classification: {e}"
                        )

    else:
        st.info("Upload a fruit image to begin classification.")

# --------------------------------------------------
# MODEL COMPARISON
# --------------------------------------------------

elif page == "Model Comparison":

    st.title("📊 Model Performance Comparison")

    st.write(
        "Comparison of the three deep learning models "
        "using the same independent test dataset."
    )

    st.divider()

    st.subheader("Test Accuracy")

    st.bar_chart(MODEL_ACCURACY)

    st.subheader("Performance Metrics")

    comparison_data = {
        "Model": [
            "Custom CNN",
            "MobileNetV2",
            "ResNet50"
        ],
        "Test Accuracy (%)": [
            97.78, 99.44, 99.59
        ],
        "Macro Precision (%)": [
            97.78, 99.45, 99.59
        ],
        "Macro Recall (%)": [
            97.80, 99.43, 99.57
        ],
        "Macro F1-score (%)": [
            97.78, 99.44, 99.58
        ],
        "Test Loss": [
            0.0566, 0.0189, 0.0160
        ]
    }

    st.dataframe(
        comparison_data,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Best Performing Model")

    st.success(
        "ResNet50 achieved the highest test accuracy "
        "of 99.59% and the lowest test loss of 0.0160."
    )

    st.write(
        "ResNet50 is selected as the recommended model "
        "for the fruit freshness classification system."
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "IMJ41203 Artificial Intelligence | "
    "UniMAP | Fruit Freshness Classification Project"
)
