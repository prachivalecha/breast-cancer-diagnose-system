import os
import joblib
import numpy as np
import streamlit as st
import tensorflow as tf

# ==========================================
# 1. PAGE CONFIGURATION & METADATA
# ==========================================
st.set_page_config(
    page_title="Breast Cancer AI Detection System",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==========================================
# 2. CUSTOM CSS - DARK MEDICAL GLASSMORPHISM
# ==========================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');

/* Global Reset & Typography */
html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif !important;
    background-color: #0b0f19 !important;
    color: #e2e8f0 !important;
}

/* Hide Default Streamlit Chrome */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}
.stDeployButton {display:none;}

/* Animated Gradient Background */
.stApp {
    background: radial-gradient(circle at 10% 20%, rgba(14, 165, 233, 0.15) 0%, transparent 40%),
                radial-gradient(circle at 90% 80%, rgba(139, 92, 246, 0.15) 0%, transparent 40%),
                radial-gradient(circle at 50% 50%, rgba(15, 23, 42, 0.8) 0%, #070a12 100%) !important;
    background-attachment: fixed !important;
}

/* Glassmorphic Container Cards */
.glass-card {
    background: rgba(15, 23, 42, 0.65);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 20px;
    padding: 28px;
    margin-bottom: 24px;
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
    transition: transform 0.3s ease, border-color 0.3s ease, box-shadow 0.3s ease;
}

.glass-card:hover {
    border-color: rgba(56, 189, 248, 0.3);
    box-shadow: 0 12px 40px 0 rgba(14, 165, 233, 0.15);
}

/* Hero Section Banner */
.hero-container {
    background: linear-gradient(135deg, rgba(14, 165, 233, 0.15) 0%, rgba(139, 92, 246, 0.2) 100%);
    border: 1px solid rgba(56, 189, 248, 0.2);
    border-radius: 24px;
    padding: 40px;
    text-align: center;
    margin-bottom: 30px;
    position: relative;
    overflow: hidden;
}

.hero-title {
    font-size: 2.8rem;
    font-weight: 700;
    background: linear-gradient(90deg, #38bdf8, #818cf8, #c084fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 12px;
}

.hero-subtitle {
    font-size: 1.2rem;
    color: #94a3b8;
    margin-bottom: 20px;
    font-weight: 400;
}

/* Stat Cards */
.stat-card {
    background: rgba(30, 41, 59, 0.5);
    border: 1px solid rgba(255, 255, 255, 0.05);
    border-radius: 16px;
    padding: 20px;
    text-align: center;
    transition: all 0.3s ease;
}

.stat-card:hover {
    transform: translateY(-5px);
    background: rgba(30, 41, 59, 0.8);
    border-color: rgba(56, 189, 248, 0.4);
}

.stat-icon {
    font-size: 2rem;
    margin-bottom: 8px;
}

.stat-title {
    font-size: 1.1rem;
    font-weight: 600;
    color: #f8fafc;
}

.stat-desc {
    font-size: 0.85rem;
    color: #64748b;
}

/* Input Styles Overrides */
.stNumberInput > div > div > input {
    background-color: rgba(15, 23, 42, 0.8) !important;
    color: #f8fafc !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    border-radius: 10px !important;
}

.stNumberInput > div > div > input:focus {
    border-color: #38bdf8 !important;
    box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.2) !important;
}

/* Custom Styled Action Button */
.stButton > button {
    width: 100%;
    background: linear-gradient(90deg, #0284c7 0%, #4f46e5 50%, #7c3aed 100%) !important;
    color: white !important;
    font-size: 1.2rem !important;
    font-weight: 600 !important;
    padding: 16px 32px !important;
    border-radius: 14px !important;
    border: none !important;
    box-shadow: 0 4px 20px rgba(79, 70, 229, 0.4) !important;
    transition: all 0.3s ease !important;
    cursor: pointer !important;
}

.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 30px rgba(79, 70, 229, 0.6) !important;
}

/* Result Cards Styling */
.result-benign {
    background: rgba(16, 185, 129, 0.1);
    border: 2px solid #10b981;
    border-radius: 20px;
    padding: 30px;
    text-align: center;
}

.result-malignant {
    background: rgba(239, 68, 68, 0.1);
    border: 2px solid #ef4444;
    border-radius: 20px;
    padding: 30px;
    text-align: center;
}

.badge-benign {
    background-color: #10b981;
    color: #ffffff;
    padding: 6px 16px;
    border-radius: 50px;
    font-weight: 600;
    display: inline-block;
    margin-bottom: 15px;
}

.badge-malignant {
    background-color: #ef4444;
    color: #ffffff;
    padding: 6px 16px;
    border-radius: 50px;
    font-weight: 600;
    display: inline-block;
    margin-bottom: 15px;
}

/* Timeline Custom UI */
.timeline-item {
    padding: 16px 20px;
    background: rgba(30, 41, 59, 0.4);
    border-left: 4px solid #38bdf8;
    border-radius: 0 12px 12px 0;
    margin-bottom: 12px;
}

/* Section Titles */
.section-header {
    font-size: 1.6rem;
    font-weight: 600;
    color: #f1f5f9;
    margin-bottom: 20px;
    display: flex;
    align-items: center;
    gap: 10px;
}

/* Custom Tabs Styling */
.stTabs [data-baseweb="tab-list"] {
    gap: 10px;
    background-color: rgba(15, 23, 42, 0.5);
    padding: 8px;
    border-radius: 12px;
}

.stTabs [data-baseweb="tab"] {
    height: 45px;
    border-radius: 8px;
    color: #94a3b8;
    font-weight: 500;
}

.stTabs [aria-selected="true"] {
    background-color: rgba(56, 189, 248, 0.15) !important;
    color: #38bdf8 !important;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. RESOURCE LOADING WITH CACHING
# ==========================================
@st.cache_resource(show_spinner=False)
def load_ml_assets():
    scaler_path = "breast_cancer_scaler.pkl"
    model_path = "breast_cancer_model.h5"

    scaler = None
    model = None

    if os.path.exists(scaler_path):
        scaler = joblib.load(scaler_path)
    
    if os.path.exists(model_path):
        model = tf.keras.models.load_model(model_path)

    return scaler, model

scaler, model = load_ml_assets()

# Verify Assets Exist
if scaler is None or model is None:
    st.error("🚨 Critical System Error: Required Machine Learning assets are missing!")
    st.info("Please ensure `breast_cancer_scaler.pkl` and `breast_cancer_model.h5` exist in the application root directory.")
    st.stop()


# ==========================================
# 4. HERO BANNER
# ==========================================
st.markdown("""
<div class="hero-container">
    <div class="hero-title">🔬 Breast Cancer Detection System</div>
    <div class="hero-subtitle">AI-Powered Early Breast Cancer Risk Assessment using Deep Neural Networks</div>
    <p style="color: #cbd5e1; max-width: 800px; margin: 0 auto;">
        This advanced clinical assistant uses a deep learning network trained on digitized fine-needle aspirate (FNA) 
        images of breast masses to assist in classifying tissue samples into benign or malignant categories.
    </p>
</div>
""", unsafe_allow_html=True)

# Four Statistic Cards
col_s1, col_s2, col_s3, col_s4 = st.columns(4)

with col_s1:
    st.markdown("""
    <div class="stat-card">
        <div class="stat-icon">🧠</div>
        <div class="stat-title">TensorFlow Model</div>
        <div class="stat-desc">Deep Neural Network</div>
    </div>
    """, unsafe_allow_html=True)

with col_s2:
    st.markdown("""
    <div class="stat-card">
        <div class="stat-icon">📊</div>
        <div class="stat-title">30 Features</div>
        <div class="stat-desc">Nuclear Measurements</div>
    </div>
    """, unsafe_allow_html=True)

with col_s3:
    st.markdown("""
    <div class="stat-card">
        <div class="stat-icon">⚡</div>
        <div class="stat-title">Instant Analysis</div>
        <div class="stat-desc">Real-time Inference</div>
    </div>
    """, unsafe_allow_html=True)

with col_s4:
    st.markdown("""
    <div class="stat-card">
        <div class="stat-icon">🔒</div>
        <div class="stat-title">Educational Use</div>
        <div class="stat-desc">Clinical Research Tool</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


# ==========================================
# 5. ABOUT PROJECT SECTION
# ==========================================
st.markdown("""
<div class="glass-card">
    <div class="section-header">📘 About the Project</div>
    <p style="color: #cbd5e1; line-height: 1.7;">
        <strong>Breast Cancer</strong> is one of the most prevalent cancers globally. Early detection dramatically improves survival 
        rates and treatment efficacy. Fine Needle Aspiration (FNA) cytology is a minimally invasive diagnostic technique used to evaluate cell clusters.
    </p>
    <p style="color: #cbd5e1; line-height: 1.7;">
        This artificial intelligence application utilizes a deep artificial neural network trained on nuclear feature descriptors derived 
        from FNA tissue samples. By processing quantitative characteristics such as radius, texture, perimeter, and concavity, 
        the AI evaluates complex patterns to predict whether a mass is <strong>Benign</strong> (non-cancerous) or <strong>Malignant</strong> (cancerous).
    </p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# 6. INSTRUCTIONS SECTION
# ==========================================
st.markdown("""
<div class="glass-card">
    <div class="section-header">📋 Usage Instructions</div>
    <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1deg)); gap: 15px;">
        <div style="color: #cbd5e1;">1. <strong>Fill Inputs:</strong> Provide values for all 30 medical measurements in the tabs below.</div>
        <div style="color: #cbd5e1;">2. <strong>Numeric Input:</strong> Ensure all fields contain valid numerical values.</div>
        <div style="color: #cbd5e1;">3. <strong>Precision:</strong> Decimal figures are fully supported for finer diagnostic inputs.</div>
        <div style="color: #cbd5e1;">4. <strong>Analyze:</strong> Click the "Analyze Tumour" button to trigger the model pipeline.</div>
    </div>
</div>
""", unsafe_allow_html=True)


# ==========================================
# 7. PATIENT MEDICAL MEASUREMENTS INPUTS
# ==========================================
st.markdown('<div class="section-header">🩺 Patient Medical Measurements</div>', unsafe_allow_html=True)

# Default baseline values (Dataset Means) to make inputs convenient
defaults = {
    'mean_radius': 14.12, 'mean_texture': 19.28, 'mean_perimeter': 91.96, 'mean_area': 654.88, 'mean_smoothness': 0.096,
    'mean_compactness': 0.104, 'mean_concavity': 0.088, 'mean_concave_points': 0.048, 'mean_symmetry': 0.181, 'mean_fractal_dimension': 0.062,
    'se_radius': 0.405, 'se_texture': 1.216, 'se_perimeter': 2.866, 'se_area': 40.33, 'se_smoothness': 0.007,
    'se_compactness': 0.025, 'se_concavity': 0.031, 'se_concave_points': 0.011, 'se_symmetry': 0.020, 'se_fractal_dimension': 0.003,
    'worst_radius': 16.26, 'worst_texture': 25.67, 'worst_perimeter': 107.26, 'worst_area': 880.58, 'worst_smoothness': 0.132,
    'worst_compactness': 0.254, 'worst_concavity': 0.272, 'worst_concave_points': 0.114, 'worst_symmetry': 0.290, 'worst_fractal_dimension': 0.083
}

inputs = {}

tab1, tab2, tab3 = st.tabs(["📊 Mean Metrics", "📉 Error Metrics (SE)", "⚠️ Worst Metrics"])

with tab1:
    st.caption("Average values for cell nucleus measurements")
    c1, c2, c3 = st.columns(3)
    with c1:
        inputs['mean_radius'] = st.number_input("Mean Radius", value=defaults['mean_radius'], format="%.4f", help="Mean distance from center to points on perimeter")
        inputs['mean_texture'] = st.number_input("Mean Texture", value=defaults['mean_texture'], format="%.4f", help="Standard deviation of gray-scale values")
        inputs['mean_perimeter'] = st.number_input("Mean Perimeter", value=defaults['mean_perimeter'], format="%.4f", help="Mean core tumor perimeter size")
        inputs['mean_area'] = st.number_input("Mean Area", value=defaults['mean_area'], format="%.2f", help="Mean tumor surface area")
    with c2:
        inputs['mean_smoothness'] = st.number_input("Mean Smoothness", value=defaults['mean_smoothness'], format="%.4f", help="Local variation in radius lengths")
        inputs['mean_compactness'] = st.number_input("Mean Compactness", value=defaults['mean_compactness'], format="%.4f", help="Perimeter^2 / area - 1.0")
        inputs['mean_concavity'] = st.number_input("Mean Concavity", value=defaults['mean_concavity'], format="%.4f", help="Severity of concave portions of contour")
    with c3:
        inputs['mean_concave_points'] = st.number_input("Mean Concave Points", value=defaults['mean_concave_points'], format="%.4f", help="Number of concave portions of contour")
        inputs['mean_symmetry'] = st.number_input("Mean Symmetry", value=defaults['mean_symmetry'], format="%.4f", help="Cellular nucleus symmetry score")
        inputs['mean_fractal_dimension'] = st.number_input("Mean Fractal Dimension", value=defaults['mean_fractal_dimension'], format="%.4f", help="Coastline approximation - 1")

with tab2:
    st.caption("Standard error values for cell nucleus measurements")
    c1, c2, c3 = st.columns(3)
    with c1:
        inputs['se_radius'] = st.number_input("Radius Error", value=defaults['se_radius'], format="%.4f", help="Standard error for radius metric")
        inputs['se_texture'] = st.number_input("Texture Error", value=defaults['se_texture'], format="%.4f", help="Standard error for texture metric")
        inputs['se_perimeter'] = st.number_input("Perimeter Error", value=defaults['se_perimeter'], format="%.4f", help="Standard error for perimeter metric")
        inputs['se_area'] = st.number_input("Area Error", value=defaults['se_area'], format="%.2f", help="Standard error for area metric")
    with c2:
        inputs['se_smoothness'] = st.number_input("Smoothness Error", value=defaults['se_smoothness'], format="%.4f", help="Standard error for smoothness metric")
        inputs['se_compactness'] = st.number_input("Compactness Error", value=defaults['se_compactness'], format="%.4f", help="Standard error for compactness metric")
        inputs['se_concavity'] = st.number_input("Concavity Error", value=defaults['se_concavity'], format="%.4f", help="Standard error for concavity metric")
    with c3:
        inputs['se_concave_points'] = st.number_input("Concave Points Error", value=defaults['se_concave_points'], format="%.4f", help="Standard error for concave points metric")
        inputs['se_symmetry'] = st.number_input("Symmetry Error", value=defaults['se_symmetry'], format="%.4f", help="Standard error for symmetry metric")
        inputs['se_fractal_dimension'] = st.number_input("Fractal Dimension Error", value=defaults['se_fractal_dimension'], format="%.4f", help="Standard error for fractal dimension metric")

with tab3:
    st.caption("Worst (largest/worst case) measurements for cell nucleus")
    c1, c2, c3 = st.columns(3)
    with c1:
        inputs['worst_radius'] = st.number_input("Worst Radius", value=defaults['worst_radius'], format="%.4f", help="Worst case radius size")
        inputs['worst_texture'] = st.number_input("Worst Texture", value=defaults['worst_texture'], format="%.4f", help="Worst case texture metric")
        inputs['worst_perimeter'] = st.number_input("Worst Perimeter", value=defaults['worst_perimeter'], format="%.4f", help="Worst case perimeter size")
        inputs['worst_area'] = st.number_input("Worst Area", value=defaults['worst_area'], format="%.2f", help="Worst case surface area")
    with c2:
        inputs['worst_smoothness'] = st.number_input("Worst Smoothness", value=defaults['worst_smoothness'], format="%.4f", help="Worst case cell smoothness")
        inputs['worst_compactness'] = st.number_input("Worst Compactness", value=defaults['worst_compactness'], format="%.4f", help="Worst case cell compactness")
        inputs['worst_concavity'] = st.number_input("Worst Concavity", value=defaults['worst_concavity'], format="%.4f", help="Worst case cell concavity")
    with c3:
        inputs['worst_concave_points'] = st.number_input("Worst Concave Points", value=defaults['worst_concave_points'], format="%.4f", help="Worst case concave points count")
        inputs['worst_symmetry'] = st.number_input("Worst Symmetry", value=defaults['worst_symmetry'], format="%.4f", help="Worst case cellular symmetry")
        inputs['worst_fractal_dimension'] = st.number_input("Worst Fractal Dimension", value=defaults['worst_fractal_dimension'], format="%.4f", help="Worst case fractal dimension")

st.markdown("<br>", unsafe_allow_html=True)


# ==========================================
# 8. PREDICTION CENTER & LOGIC
# ==========================================
st.markdown("""
<div class="glass-card" style="text-align: center;">
    <h2 style="margin-bottom: 20px;">⚡ AI Prediction Center</h2>
</div>
""", unsafe_allow_html=True)

analyze_button = st.button("🧠 Analyze Tumour")

if analyze_button:
    # Build array in explicit exact feature order expected by Breast Cancer Dataset
    feature_order = [
        'mean_radius', 'mean_texture', 'mean_perimeter', 'mean_area', 'mean_smoothness',
        'mean_compactness', 'mean_concavity', 'mean_concave_points', 'mean_symmetry', 'mean_fractal_dimension',
        'se_radius', 'se_texture', 'se_perimeter', 'se_area', 'se_smoothness',
        'se_compactness', 'se_concavity', 'se_concave_points', 'se_symmetry', 'se_fractal_dimension',
        'worst_radius', 'worst_texture', 'worst_perimeter', 'worst_area', 'worst_smoothness',
        'worst_compactness', 'worst_concavity', 'worst_concave_points', 'worst_symmetry', 'worst_fractal_dimension'
    ]
    
    try:
        raw_values = np.array([float(inputs[feat]) for feat in feature_order]).reshape(1, -1)
        
        # Preprocessing using saved StandardScaler
        scaled_values = scaler.transform(raw_values)
        
        # Inference using loaded TensorFlow model
        raw_pred = model.predict(scaled_values)
        
        # Handle single probability sigmoid output or 2-class softmax
        if raw_pred.shape[-1] == 1:
            prob_malignant = float(raw_pred[0][0])
            prob_benign = 1.0 - prob_malignant
        else:
            # Assuming class index 0: Benign, index 1: Malignant
            prob_benign = float(raw_pred[0][0])
            prob_malignant = float(raw_pred[0][1])

        # Determine Prediction Category
        is_malignant = prob_malignant > 0.5
        confidence = (prob_malignant if is_malignant else prob_benign) * 100

        st.markdown("<br>", unsafe_allow_html=True)

        if not is_malignant:
            st.markdown(f"""
            <div class="result-benign">
                <div class="badge-benign">🟢 BENIGN (NON-CANCEROUS)</div>
                <h1 style="color: #10b981; font-size: 3rem; margin: 10px 0;">{confidence:.2f}% Confidence</h1>
                <p style="font-size: 1.1rem; color: #e2e8f0;">
                    The deep neural network predicts that the input features closely align with non-malignant tissue traits.
                </p>
                <hr style="border-color: rgba(16, 185, 129, 0.2); margin: 20px 0;">
                <p style="color: #94a3b8; font-size: 0.95rem;">
                    💡 <strong>Recommendation:</strong> Continue with standard health check-ups and routine clinical screenings as advised by your healthcare provider.
                </p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-malignant">
                <div class="badge-malignant">🚨 MALIGNANT (CANCEROUS)</div>
                <h1 style="color: #ef4444; font-size: 3rem; margin: 10px 0;">{confidence:.2f}% Confidence</h1>
                <p style="font-size: 1.1rem; color: #e2e8f0;">
                    The deep neural network detected structural feature characteristics elevated toward malignant patterns.
                </p>
                <hr style="border-color: rgba(239, 68, 68, 0.2); margin: 20px 0;">
                <p style="color: #94a3b8; font-size: 0.95rem;">
                    💡 <strong>Recommendation:</strong> Immediate consultation with a licensed clinical oncologist is recommended for additional diagnostic validation (biopsy, imaging).
                </p>
            </div>
            """, unsafe_allow_html=True)

    except Exception as e:
        st.error(f"An error occurred during feature processing and prediction: {str(e)}")

st.markdown("<br>", unsafe_allow_html=True)


# ==========================================
# 9. HOW IT WORKS TIMELINE
# ==========================================
st.markdown("""
<div class="glass-card">
    <div class="section-header">⚙️ How It Works</div>
    <div class="timeline-item">
        <strong>Step 1: Input Measurement Entry</strong><br>
        <span style="color: #94a3b8;">User inputs 30 structural cellular parameters extracted from FNA diagnostic images.</span>
    </div>
    <div class="timeline-item">
        <strong>Step 2: Data Validation & Preprocessing</strong><br>
        <span style="color: #94a3b8;">Inputs are verified for non-empty numerical values and structured into standard array configurations.</span>
    </div>
    <div class="timeline-item">
        <strong>Step 3: StandardScaler Transformation</strong><br>
        <span style="color: #94a3b8;">Features are scaled via `breast_cancer_scaler.pkl` to normalize ranges to zero mean and unit variance.</span>
    </div>
    <div class="timeline-item">
        <strong>Step 4: Deep Neural Inference</strong><br>
        <span style="color: #94a3b8;">The pre-trained TensorFlow network (`breast_cancer_model.h5`) computes internal activation mappings.</span>
    </div>
    <div class="timeline-item">
        <strong>Step 5: Diagnostic Classification Output</strong><br>
        <span style="color: #94a3b8;">The system renders the diagnosis (Benign/Malignant) alongside model confidence percentages.</span>
    </div>
</div>
""", unsafe_allow_html=True)


# ==========================================
# 10. TECHNOLOGY STACK & MODEL INFO
# ==========================================
c_tech, c_model = st.columns(2)

with c_tech:
    st.markdown("""
    <div class="glass-card" style="height: 100%;">
        <div class="section-header">🛠️ Technology Stack</div>
        <ul style="list-style-type: none; padding-left: 0; color: #cbd5e1; line-height: 2;">
            <li>🐍 <strong>Python:</strong> Core Development Language</li>
            <li>🧠 <strong>TensorFlow / Keras:</strong> Deep Learning Architecture</li>
            <li>📊 <strong>NumPy & Pandas:</strong> Feature Array Transformations</li>
            <li>⚙️ <strong>Scikit-Learn:</strong> Data Normalization Pipelines</li>
            <li>📦 <strong>Joblib:</strong> Model Serialized Asset Loader</li>
            <li>🎨 <strong>Streamlit:</strong> Interactive Web User Interface</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

with c_model:
    st.markdown("""
    <div class="glass-card" style="height: 100%;">
        <div class="section-header">ℹ️ Model Information</div>
        <table style="width: 100%; color: #cbd5e1; border-collapse: collapse;">
            <tr style="border-bottom: 1px solid rgba(255,255,255,0.1); line-height: 2.5;">
                <td><strong>Framework</strong></td>
                <td style="color: #38bdf8;">TensorFlow / Keras H5</td>
            </tr>
            <tr style="border-bottom: 1px solid rgba(255,255,255,0.1); line-height: 2.5;">
                <td><strong>Preprocessing</strong></td>
                <td style="color: #38bdf8;">StandardScaler</td>
            </tr>
            <tr style="border-bottom: 1px solid rgba(255,255,255,0.1); line-height: 2.5;">
                <td><strong>Input Features</strong></td>
                <td style="color: #38bdf8;">30 Numerical Dimensions</td>
            </tr>
            <tr style="line-height: 2.5;">
                <td><strong>Target Outputs</strong></td>
                <td style="color: #38bdf8;">Benign (0) / Malignant (1)</td>
            </tr>
        </table>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


# ==========================================
# 11. DISCLAIMERS AND WARNINGS
# ==========================================
c_disc, c_warn = st.columns(2)

with c_disc:
    st.markdown("""
    <div style="background: rgba(234, 179, 8, 0.1); border: 1px solid #eab308; border-radius: 16px; padding: 20px; height: 100%;">
        <h4 style="color: #eab308; margin-top: 0; display: flex; align-items: center; gap: 8px;">
            ⚠️ Medical Disclaimer
        </h4>
        <p style="color: #fef08a; font-size: 0.9rem; margin-bottom: 0; line-height: 1.6;">
            This system is strictly designed for <strong>educational and research purposes</strong>. 
            It is not a certified medical device and must never replace official medical diagnoses, qualified physician reviews, or standard lab biopsies.
        </p>
    </div>
    """, unsafe_allow_html=True)

with c_warn:
    st.markdown("""
    <div style="background: rgba(239, 68, 68, 0.1); border: 1px solid #ef4444; border-radius: 16px; padding: 20px; height: 100%;">
        <h4 style="color: #ef4444; margin-top: 0; display: flex; align-items: center; gap: 8px;">
            🚨 Operational Warning
        </h4>
        <p style="color: #fca5a5; font-size: 0.9rem; margin-bottom: 0; line-height: 1.6;">
            Inaccurate, arbitrary, or out-of-range numerical metrics will lead to invalid neural outputs. 
            Never make clinical choices or medical treatment decisions based on automated machine predictions.
        </p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


# ==========================================
# 12. CREDITS & DEVELOPER INFORMATION
# ==========================================
st.markdown("""
<div class="glass-card" style="text-align: center;">
    <div class="section-header" style="justify-content: center;">👩‍💻 System Developer Credits</div>
    <h3 style="color: #38bdf8; margin: 5px 0;">Prachi Valecha</h3>
    <p style="color: #cbd5e1; margin-bottom: 4px;">Bachelor of Computer Applications (BCA)</p>
    <p style="color: #818cf8; font-weight: 500; margin-bottom: 4px;">Cloud Technology & Information Security</p>
    <p style="color: #94a3b8; font-size: 0.95rem;">Panipat Institute of Engineering & Technology (PIET)</p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# 13. FOOTER
# ==========================================
st.markdown("""
<div style="text-align: center; padding: 30px 0; color: #64748b; font-size: 0.9rem;">
    <p>Thank you for using the Breast Cancer Early Detection System 🔬</p>
    <p style="font-size: 0.8rem;">Powered by TensorFlow & Streamlit | Dark Healthcare UI/UX Platform</p>
</div>
""", unsafe_allow_html=True)
