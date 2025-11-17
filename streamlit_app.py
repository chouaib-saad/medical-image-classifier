"""
Medical Image Classifier - Professional Web Application
"""

import streamlit as st
import numpy as np
import cv2
from PIL import Image
import os

# Page configuration with professional settings
st.set_page_config(
    page_title="Medical Image Classifier | Pneumonia Detection",
    page_icon="⚕️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for professional styling
st.markdown("""
<style>
    /* Main theme colors - Professional Blue/Gray palette */
    :root {
        --primary-color: #1e3a8a;
        --secondary-color: #64748b;
        --accent-color: #0ea5e9;
        --success-color: #10b981;
        --warning-color: #f59e0b;
        --danger-color: #ef4444;
        --background: #f8fafc;
        --card-background: #ffffff;
        --text-primary: #1e293b;
        --text-secondary: #64748b;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Main container styling */
    .main {
        background-color: var(--background);
        padding: 2rem 1rem;
    }
    
    /* Professional header */
    .professional-header {
        background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 100%);
        padding: 2.5rem 2rem;
        border-radius: 12px;
        margin-bottom: 2rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    .professional-header h1 {
        color: white;
        font-size: 2.5rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.5px;
    }
    
    .professional-header p {
        color: rgba(255, 255, 255, 0.9);
        font-size: 1.1rem;
        margin-top: 0.5rem;
        font-weight: 400;
    }
    
    /* Card styling */
    .card {
        background: var(--card-background);
        border-radius: 10px;
        padding: 1.5rem;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.1);
        margin-bottom: 1.5rem;
        border: 1px solid #e2e8f0;
    }
    
    .card-header {
        font-size: 1.25rem;
        font-weight: 600;
        color: var(--text-primary);
        margin-bottom: 1rem;
        padding-bottom: 0.75rem;
        border-bottom: 2px solid #e2e8f0;
    }
    
    /* Professional metrics */
    .metric-card {
        background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%);
        border-radius: 8px;
        padding: 1.25rem;
        text-align: center;
        border: 1px solid #e2e8f0;
        transition: transform 0.2s;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: var(--primary-color);
        margin-bottom: 0.25rem;
    }
    
    .metric-label {
        font-size: 0.875rem;
        color: var(--text-secondary);
        text-transform: uppercase;
        letter-spacing: 0.5px;
        font-weight: 500;
    }
    
    /* Result cards */
    .result-normal {
        background: linear-gradient(135deg, #d1fae5 0%, #a7f3d0 100%);
        border-left: 4px solid var(--success-color);
        padding: 1.5rem;
        border-radius: 8px;
        margin: 1rem 0;
    }
    
    .result-pneumonia {
        background: linear-gradient(135deg, #fee2e2 0%, #fecaca 100%);
        border-left: 4px solid var(--danger-color);
        padding: 1.5rem;
        border-radius: 8px;
        margin: 1rem 0;
    }
    
    .result-title {
        font-size: 1.5rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    
    .confidence-value {
        font-size: 2.5rem;
        font-weight: 800;
        margin: 0.5rem 0;
    }
    
    /* Professional button styling */
    .stButton > button {
        background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        transition: all 0.3s;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.15);
    }
    
    /* Upload section styling */
    .uploadedFile {
        border: 2px dashed #cbd5e1;
        border-radius: 8px;
        padding: 1rem;
        background: #f8fafc;
    }
    
    /* Progress bar customization */
    .stProgress > div > div > div {
        background: linear-gradient(90deg, #1e3a8a 0%, #3b82f6 100%);
        border-radius: 4px;
    }
    
    /* Info boxes */
    .info-box {
        background: #eff6ff;
        border-left: 4px solid var(--accent-color);
        padding: 1rem;
        border-radius: 6px;
        margin: 1rem 0;
    }
    
    .warning-box {
        background: #fffbeb;
        border-left: 4px solid var(--warning-color);
        padding: 1rem;
        border-radius: 6px;
        margin: 1rem 0;
    }
    
    /* Table styling */
    .detail-table {
        width: 100%;
        border-collapse: collapse;
        margin: 1rem 0;
    }
    
    .detail-table td {
        padding: 0.75rem;
        border-bottom: 1px solid #e2e8f0;
    }
    
    .detail-table td:first-child {
        font-weight: 600;
        color: var(--text-secondary);
        width: 40%;
    }
    
    /* Image container */
    .image-container {
        max-width: 400px;
        margin: 0 auto;
        border-radius: 8px;
        overflow: hidden;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    /* Footer styling */
    .professional-footer {
        text-align: center;
        padding: 2rem 1rem;
        margin-top: 3rem;
        border-top: 1px solid #e2e8f0;
        color: var(--text-secondary);
    }
    
    /* Hide default streamlit elements */
    div[data-testid="stDecoration"] {
        display: none;
    }
</style>
""", unsafe_allow_html=True)

def load_model():
    """Load the trained model"""
    try:
        import tensorflow as tf
        model_path = "models/medical_classifier_model.h5"
        
        if os.path.exists(model_path):
            model = tf.keras.models.load_model(model_path)
            return model
        else:
            return None
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

def preprocess_image(image, target_size=(224, 224)):
    """Preprocess uploaded image for prediction"""
    try:
        # Convert PIL image to numpy array
        img_array = np.array(image)
        
        # Convert to RGB if needed
        if len(img_array.shape) == 3 and img_array.shape[2] == 4:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
        elif len(img_array.shape) == 2:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
        
        # Resize image
        img_resized = cv2.resize(img_array, target_size)
        
        # Normalize pixel values
        img_normalized = img_resized.astype('float32') / 255.0
        
        # Add batch dimension
        img_batch = np.expand_dims(img_normalized, axis=0)
        
        return img_batch
    except Exception as e:
        st.error(f"Error preprocessing image: {e}")
        return None

def predict_pneumonia(model, image):
    """Make prediction on uploaded image"""
    try:
        preprocessed_image = preprocess_image(image)
        
        if preprocessed_image is None:
            return None
        
        # Make prediction
        prediction = model.predict(preprocessed_image, verbose=0)
        confidence = float(prediction[0][0])
        
        # Interpret prediction
        if confidence > 0.5:
            predicted_class = "Pneumonia"
            confidence_percent = confidence * 100
        else:
            predicted_class = "Normal"
            confidence_percent = (1 - confidence) * 100
        
        return {
            'class': predicted_class,
            'confidence': confidence_percent,
            'raw_prediction': confidence
        }
    except Exception as e:
        st.error(f"Error making prediction: {e}")
        return None

def main():
    """Main Streamlit application"""
    
    # Professional Header
    st.markdown("""
    <div class="professional-header">
        <h1>⚕️ Medical Image Classifier</h1>
        <p>Advanced AI-Powered Pneumonia Detection System</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Load model
    model = load_model()
    
    if model is None:
        st.error("Model not found. Please train the model first by running: `python src/model_training.py`")
        st.stop()
    
    # Main Layout
    col1, col2 = st.columns([1, 1.2], gap="large")
    
    with col1:
        st.markdown('<div class="card-header">Upload Medical Image</div>', unsafe_allow_html=True)
        
        uploaded_file = st.file_uploader(
            "Select chest X-ray image (PNG, JPG, JPEG)",
            type=['png', 'jpg', 'jpeg'],
            help="Upload a chest X-ray image for analysis",
            label_visibility="collapsed"
        )
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            
            # Display image in container
            st.markdown('<div class="image-container">', unsafe_allow_html=True)
            st.image(image, use_column_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Image metadata
            st.markdown("---")
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown(f"**Dimensions:** {image.size[0]} × {image.size[1]}px")
            with col_b:
                st.markdown(f"**Size:** {uploaded_file.size / 1024:.1f} KB")
        else:
            st.markdown("""
            <div class="info-box">
                <strong>Instructions:</strong><br>
                • Upload a chest X-ray image in PNG, JPG, or JPEG format<br>
                • Recommended image size: 224x224 pixels or larger<br>
                • Clear, high-quality images produce better results
            </div>
            """, unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="card-header">Analysis Results</div>', unsafe_allow_html=True)
        
        if uploaded_file is not None:
            # Make prediction
            with st.spinner("Analyzing image..."):
                result = predict_pneumonia(model, image)
            
            if result is not None:
                # Display results based on prediction
                if result['class'] == "Pneumonia":
                    st.markdown(f"""
                    <div class="result-pneumonia">
                        <div class="result-title" style="color: #dc2626;">PNEUMONIA DETECTED</div>
                        <div class="confidence-value" style="color: #dc2626;">{result['confidence']:.1f}%</div>
                        <p style="margin: 0; color: #991b1b;">Confidence Level</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="result-normal">
                        <div class="result-title" style="color: #059669;">NORMAL</div>
                        <div class="confidence-value" style="color: #059669;">{result['confidence']:.1f}%</div>
                        <p style="margin: 0; color: #047857;">Confidence Level</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Progress bar
                st.progress(result['confidence'] / 100)
                
                # Technical Details
                st.markdown("### Technical Details")
                st.markdown(f"""
                <table class="detail-table">
                    <tr>
                        <td>Prediction Score</td>
                        <td><strong>{result['raw_prediction']:.4f}</strong></td>
                    </tr>
                    <tr>
                        <td>Classification Threshold</td>
                        <td><strong>0.5000</strong></td>
                    </tr>
                    <tr>
                        <td>Model Architecture</td>
                        <td><strong>Deep CNN (4 Blocks)</strong></td>
                    </tr>
                    <tr>
                        <td>Input Resolution</td>
                        <td><strong>224 × 224 pixels</strong></td>
                    </tr>
                </table>
                """, unsafe_allow_html=True)
                
                # Medical Disclaimer
                st.markdown("""
                <div class="warning-box">
                    <strong>Medical Disclaimer:</strong> This tool is for educational and research purposes only. 
                    Results should not be used as a substitute for professional medical diagnosis. 
                    Always consult qualified healthcare professionals for medical decisions.
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="info-box">
                <strong>Awaiting Image Upload</strong><br>
                Please upload a chest X-ray image to begin analysis.
            </div>
            """, unsafe_allow_html=True)
    
    # Model Information Section
    st.markdown("---")
    st.markdown('<div class="card-header">Model Performance Metrics</div>', unsafe_allow_html=True)
    
    col3, col4, col5, col6 = st.columns(4)
    
    with col3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">CNN</div>
            <div class="metric-label">Architecture</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">1.4M</div>
            <div class="metric-label">Parameters</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col5:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">1,000</div>
            <div class="metric-label">Training Samples</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col6:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">224px</div>
            <div class="metric-label">Input Size</div>
        </div>
        """, unsafe_allow_html=True)
    
    # Model Architecture Details (Collapsible)
    with st.expander("View Model Architecture"):
        st.markdown("""
        **Network Architecture:**
        
        | Layer Type | Output Shape | Parameters |
        |------------|--------------|------------|
        | Input Layer | 224 × 224 × 3 | - |
        | Conv2D Block 1 | 112 × 112 × 32 | 10,272 |
        | Conv2D Block 2 | 56 × 56 × 64 | 55,936 |
        | Conv2D Block 3 | 28 × 28 × 128 | 221,952 |
        | Conv2D Block 4 | 14 × 14 × 256 | 886,272 |
        | Global Avg Pool | 256 | - |
        | Dense Layer 1 | 512 | 131,584 |
        | Dense Layer 2 | 256 | 131,328 |
        | Output Layer | 1 | 257 |
        
        **Training Configuration:**
        - Optimizer: Adam (lr=0.0001)
        - Loss Function: Binary Crossentropy
        - Metrics: Accuracy, Precision, Recall
        - Data Augmentation: Rotation, Shift, Zoom, Flip
        - Regularization: Dropout (0.25-0.5), Batch Normalization
        """)
    
    # Footer
    st.markdown("""
    <div class="professional-footer">
        <p style="margin: 0; font-size: 0.875rem;">
            Medical Image Classifier v1.0 | Powered by TensorFlow & Streamlit
        </p>
        <p style="margin-top: 0.5rem; font-size: 0.75rem;">
            For research and educational purposes only
        </p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
