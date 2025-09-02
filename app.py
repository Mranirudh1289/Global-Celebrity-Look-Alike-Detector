# -------------------- IMPORTS --------------------
import streamlit as st
from PIL import Image
import os
import cv2
import numpy as np
import pickle
import threading
import re

# TensorFlow/Keras imports
from keras_vggface.vggface import VGGFace
from keras_vggface.utils import preprocess_input

from mtcnn import MTCNN

def clean_celeb_name(filename):
    # 1️⃣ Remove path and extension
    name = os.path.splitext(os.path.basename(filename))[0]

    # 2️⃣ Remove trailing numbers
    name = re.sub(r'\d+$', '', name)

    # 3️⃣ Replace underscores, hyphens, or dots with spaces
    name = re.sub(r'[_\-.]+', ' ', name)

    # 4️⃣ Split camel case words: e.g., 'SalmanKhan' -> 'Salman Khan'
    name = re.sub(r'([a-z])([A-Z])', r'\1 \2', name)

    # 5️⃣ Capitalize first letter of each word
    name = ' '.join([word.capitalize() for word in name.split()])

    return name

# -------------------- SETUP --------------------
# Ensure uploads folder exists
if not os.path.exists('uploads'):
    os.makedirs('uploads')

# Load embeddings & filenames
feature_list = pickle.load(open('embedding.pkl', 'rb'))
filenames = pickle.load(open('filenames.pkl', 'rb'))

# Load model
model = VGGFace(model='resnet50', include_top=False, input_shape=(224, 224, 3), pooling='avg')
detector = MTCNN()
feature_list = pickle.load(open('embedding.pkl', 'rb'))
filenames = pickle.load(open('filenames.pkl', 'rb'))

# -------------------- FUNCTIONS --------------------
def save_uploaded_image(uploaded_img):
    try:
        path = os.path.join('uploads', uploaded_img.name)
        with open(path, 'wb') as f:
            f.write(uploaded_img.getbuffer())
        return path
    except Exception as e:
        st.error(f"Error saving image: {e}")
        return None

def extract_features_threadsafe(img_path, model, detector):
    """
    Run face detection + feature extraction safely in a thread to prevent Streamlit crashes.
    """
    result_holder = {}

    def process():
        img = cv2.imread(img_path)
        faces = detector.detect_faces(img)
        if len(faces) == 0:
            result_holder['features'] = None
            return

        x, y, w, h = faces[0]['box']
        face = img[y:y+h, x:x+w]

        image_pil = Image.fromarray(face).resize((224, 224))
        face_array = np.array(image_pil).astype('float32')
        expanded_img = np.expand_dims(face_array, axis=0)
        preprocess_img = preprocess_input(expanded_img)
        result_holder['features'] = model.predict(preprocess_img).flatten()

    t = threading.Thread(target=process)
    t.start()
    t.join()

    return result_holder.get('features', None)

def recommend(features):
    """
    Compare features with all stored embeddings and return the most similar image path.
    """
    if features is None:
        return None

    similarities = []
    for i in range(len(feature_list)):
        sim = np.dot(features, feature_list[i]) / (np.linalg.norm(features) * np.linalg.norm(feature_list[i]))
        similarities.append(sim)

    index_pos = int(np.argmax(similarities))
    return filenames[index_pos]

# -------------------- STREAMLIT APP --------------------
st.title("Celebrity Look-Alike Detector")

uploaded_img = st.file_uploader("Choose an image", type=['jpg', 'jpeg', 'png', 'webp'])

if uploaded_img is not None:
    img_path = save_uploaded_image(uploaded_img)
    if img_path:
        display_img = Image.open(img_path)

        with st.spinner("Detecting face and extracting features..."):
            features = extract_features_threadsafe(img_path, model, detector)

        if features is None:
            st.warning("No face detected in the image. Please try another one.")
        else:
            match_img_path = recommend(features)
        if match_img_path:
            match_img = Image.open(match_img_path)
            
            # Extract celeb name from file name
            celeb_name = os.path.splitext(os.path.basename(match_img_path))[0]  # removes directory + extension

            # Create 2 columns for side-by-side display
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Uploaded Image")
                st.image(display_img, width=300)

            with col2:
                celeb_name = clean_celeb_name(match_img_path)
                st.subheader(f"Closest Celebrity: {celeb_name}")
                st.image(match_img, width=300)


    else:
        st.warning("No match found.")
