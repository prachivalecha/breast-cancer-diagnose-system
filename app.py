# app.py

# ==========================================================
# IMPORTS
# ==========================================================
import os
import joblib
import traceback
import numpy as np
import tensorflow as tf
import gradio as gr

# ==========================================================
# LOAD MODEL & SCALER
# ==========================================================
try:
    scaler = joblib.load("breast_cancer_scaler.pkl")
    deployed_nn = tf.keras.models.load_model("breast_cancer_model.h5")
    print("✅ Deep Learning Model Loaded Successfully")
except Exception as e:
    print("Model Loading Error:", e)
    scaler = None
    deployed_nn = None

# ==========================================================
# CUSTOM PREMIUM CSS
# ==========================================================
css = """

@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&display=swap');

*{
font-family:'Poppins',sans-serif;
box-sizing:border-box;
}

body{
margin:0;
padding:0;
background:
linear-gradient(135deg,#071A2F,#0D3552,#124D77);
}

.gradio-container{
max-width:1500px !important;
margin:auto;
background:transparent;
padding:25px;
}

footer{
display:none!important;
}

h1,h2,h3,h4,h5{
margin:0;
}

.hero{

background:
linear-gradient(135deg,#007CF0,#00DFD8,#6C63FF);

padding:45px;

border-radius:28px;

text-align:center;

box-shadow:
0px 20px 60px rgba(0,0,0,.35);

margin-bottom:30px;

color:white;

}

.hero h1{

font-size:44px;

font-weight:800;

margin-bottom:12px;

}

.hero p{

font-size:18px;

opacity:.95;

max-width:900px;

margin:auto;

line-height:1.8;

}

.feature-grid{

display:grid;

grid-template-columns:
repeat(auto-fit,minmax(220px,1fr));

gap:18px;

margin-top:35px;

}

.feature{

background:
rgba(255,255,255,.12);

border:
1px solid rgba(255,255,255,.18);

backdrop-filter:blur(18px);

padding:20px;

border-radius:18px;

transition:.35s;

}

.feature:hover{

transform:translateY(-6px);

background:
rgba(255,255,255,.18);

}

.feature h3{

font-size:20px;

margin-bottom:10px;

}

.feature p{

font-size:14px;

line-height:1.7;

}

.section{

background:
rgba(255,255,255,.08);

backdrop-filter:blur(18px);

border:
1px solid rgba(255,255,255,.12);

padding:30px;

border-radius:22px;

margin-top:28px;

box-shadow:
0 10px 35px rgba(0,0,0,.18);

}

.section-title{

font-size:32px;

font-weight:700;

margin-bottom:18px;

color:white;

}

.section-text{

font-size:16px;

line-height:1.9;

color:#e5eef8;

}

.info-card{

background:
rgba(255,255,255,.07);

padding:18px;

border-left:5px solid #00d4ff;

border-radius:15px;

margin-top:18px;

}

.info-card ul{

padding-left:20px;

}

.info-card li{

margin:10px 0;

line-height:1.7;

color:white;

}

.gr-button-primary{

background:
linear-gradient(90deg,#00B4DB,#0083B0)!important;

border:none!important;

font-size:18px!important;

font-weight:600!important;

padding:14px!important;

border-radius:14px!important;

transition:.35s;

}

.gr-button-primary:hover{

transform:translateY(-3px);

box-shadow:
0 12px 30px rgba(0,180,255,.35);

}

.gr-textbox,
.gr-number{

border-radius:14px!important;

}

.result-box{

border-radius:18px;

border:2px solid #00d4ff;

background:
rgba(0,212,255,.08);

}

.tech-card{

background:
rgba(255,255,255,.08);

padding:18px;

border-radius:18px;

text-align:center;

transition:.3s;

}

.tech-card:hover{

transform:translateY(-5px);

}

.warning{

background:#fff4e5;

color:#7a4300;

padding:22px;

border-radius:18px;

border-left:6px solid orange;

}

.danger{

background:#ffe7e7;

color:#7f0000;

padding:22px;

border-radius:18px;

border-left:6px solid red;

}

.credit{

background:
linear-gradient(135deg,#101820,#1B4965);

padding:28px;

border-radius:20px;

color:white;

text-align:center;

margin-top:30px;

}

"""

# ==========================================================
# START APP
# ==========================================================

with gr.Blocks(
    css=css,
    theme=gr.themes.Soft(
        primary_hue="cyan",
        neutral_hue="slate"
    ),
    title="Breast Cancer Detection System"
) as app:

    # ======================================================
    # HERO SECTION
    # ======================================================

    gr.HTML("""

<div class="hero">

<h1>
🔬 Breast Cancer Detection System
</h1>

<p>

AI-powered Breast Cancer Prediction using a Deep Learning Neural Network.
This application analyzes thirty diagnostic tumour measurements and
predicts whether the tumour is likely to be Benign or Malignant.

The goal of this project is to demonstrate how Artificial Intelligence
can assist healthcare professionals by providing quick and data-driven
risk assessments.

</p>

<div class="feature-grid">

<div class="feature">

<h3>🧠 Deep Learning</h3>

<p>
Powered by a TensorFlow Neural Network trained for medical prediction.
</p>

</div>

<div class="feature">

<h3>⚡ Instant Analysis</h3>

<p>
Generate predictions within seconds using thirty medical features.
</p>

</div>

<div class="feature">

<h3>📊 High Accuracy</h3>

<p>
Uses standardized data preprocessing before performing prediction.
</p>

</div>

<div class="feature">

<h3>🔒 Educational</h3>

<p>
Designed for educational and research purposes only.
</p>

</div>

</div>

</div>

""")

    # ======================================================
    # ABOUT PROJECT
    # ======================================================

    gr.HTML("""

<div class="section">

<div class="section-title">

📖 About This Project

</div>

<div class="section-text">

Breast cancer is among the most common cancers affecting women worldwide.
Early diagnosis significantly improves treatment success and survival.

This application demonstrates how Artificial Intelligence and Deep Learning
can assist in medical diagnosis by learning complex relationships between
clinical tumour measurements.

The model was trained using diagnostic data consisting of thirty numerical
features extracted from breast cell samples.

After analysing the input values, the neural network predicts whether
the tumour characteristics are more consistent with:

<br><br>

🟢 <b>Benign (Non-Cancerous)</b>

<br><br>

🔴 <b>Malignant (Cancerous)</b>

</div>

</div>

""")
      # ======================================================
    # INSTRUCTIONS
    # ======================================================

    gr.HTML("""

<div class="section">

<div class="section-title">

📋 Instructions

</div>

<div class="section-text">

Please read the following instructions carefully before using the prediction system.

</div>

<div class="info-card">

<ul>

<li>✔ Fill in <b>all 30 medical measurements</b>.</li>

<li>✔ Enter <b>only numeric values</b>.</li>

<li>✔ Do not leave any field empty.</li>

<li>✔ Use decimal values wherever applicable.</li>

<li>✔ Double-check each value before submitting.</li>

<li>✔ Click <b>Analyze Tumour</b> once every field has been completed.</li>

<li>✔ The AI model will display the predicted class along with its confidence.</li>

</ul>

</div>

</div>

""")

    # ======================================================
    # MEDICAL INPUT SECTION
    # ======================================================

    gr.HTML("""

<div class="section">

<div class="section-title">

🩺 Medical Measurements

</div>

<div class="section-text">

Enter all diagnostic measurements exactly as obtained from the patient's
clinical examination or dataset.

The input features are divided into three categories for better readability.

</div>

</div>

""")

    # ======================================================
    # INPUT TABS
    # ======================================================

    with gr.Tabs():

        # ==================================================
        # TAB 1
        # ==================================================

        with gr.Tab("📊 Mean Measurements"):

            gr.Markdown("""
### Mean Tumour Characteristics

These values represent the average measurements extracted
from the tumour sample.
""")

            with gr.Row():

                with gr.Column():

                    f1 = gr.Number(
                        label="Mean Radius",
                        info="Average distance from center to boundary"
                    )

                    f2 = gr.Number(
                        label="Mean Texture",
                        info="Texture variation"
                    )

                    f3 = gr.Number(
                        label="Mean Perimeter",
                        info="Average perimeter"
                    )

                    f4 = gr.Number(
                        label="Mean Area",
                        info="Average tumour area"
                    )

                    f5 = gr.Number(
                        label="Mean Smoothness",
                        info="Surface smoothness"
                    )

                with gr.Column():

                    f6 = gr.Number(
                        label="Mean Compactness",
                        info="Compactness measurement"
                    )

                    f7 = gr.Number(
                        label="Mean Concavity",
                        info="Concavity level"
                    )

                    f8 = gr.Number(
                        label="Mean Concave Points",
                        info="Concave points"
                    )

                    f9 = gr.Number(
                        label="Mean Symmetry",
                        info="Symmetry score"
                    )

                    f10 = gr.Number(
                        label="Mean Fractal Dimension",
                        info="Fractal dimension"
                    )

        # ==================================================
        # TAB 2
        # ==================================================

        with gr.Tab("📈 Error Measurements"):

            gr.Markdown("""
### Measurement Errors

These represent the variation observed while measuring
different tumour characteristics.
""")

            with gr.Row():

                with gr.Column():

                    f11 = gr.Number(
                        label="Radius Error"
                    )

                    f12 = gr.Number(
                        label="Texture Error"
                    )

                    f13 = gr.Number(
                        label="Perimeter Error"
                    )

                    f14 = gr.Number(
                        label="Area Error"
                    )

                    f15 = gr.Number(
                        label="Smoothness Error"
                    )

                with gr.Column():

                    f16 = gr.Number(
                        label="Compactness Error"
                    )

                    f17 = gr.Number(
                        label="Concavity Error"
                    )

                    f18 = gr.Number(
                        label="Concave Points Error"
                    )

                    f19 = gr.Number(
                        label="Symmetry Error"
                    )

                    f20 = gr.Number(
                        label="Fractal Dimension Error"
                    )
                          # ==================================================
        # TAB 3
        # ==================================================

        with gr.Tab("📉 Worst Measurements"):

            gr.Markdown("""
### Worst Tumour Characteristics

These values represent the highest (worst) observed
measurements and are often highly significant for diagnosis.
""")

            with gr.Row():

                with gr.Column():

                    f21 = gr.Number(
                        label="Worst Radius",
                        info="Largest observed radius"
                    )

                    f22 = gr.Number(
                        label="Worst Texture",
                        info="Largest observed texture"
                    )

                    f23 = gr.Number(
                        label="Worst Perimeter",
                        info="Largest observed perimeter"
                    )

                    f24 = gr.Number(
                        label="Worst Area",
                        info="Largest observed area"
                    )

                    f25 = gr.Number(
                        label="Worst Smoothness",
                        info="Maximum smoothness"
                    )

                with gr.Column():

                    f26 = gr.Number(
                        label="Worst Compactness",
                        info="Maximum compactness"
                    )

                    f27 = gr.Number(
                        label="Worst Concavity",
                        info="Maximum concavity"
                    )

                    f28 = gr.Number(
                        label="Worst Concave Points",
                        info="Maximum concave points"
                    )

                    f29 = gr.Number(
                        label="Worst Symmetry",
                        info="Maximum symmetry"
                    )

                    f30 = gr.Number(
                        label="Worst Fractal Dimension",
                        info="Maximum fractal dimension"
                    )

    # ======================================================
    # AI PREDICTION CENTER
    # ======================================================

    gr.HTML("""

<div class="section">

<div class="section-title">

🤖 AI Prediction Center

</div>

<div class="section-text">

Once all measurements have been entered, click the button
below to allow the Deep Learning model to analyze the data.

The system will:

<br><br>

✅ Validate your inputs

<br>

✅ Apply StandardScaler preprocessing

<br>

✅ Run the TensorFlow Neural Network

<br>

✅ Display the prediction with confidence

</div>

</div>

""")

    with gr.Row():

        analyze_btn = gr.Button(
            "🧠 Analyze Tumour",
            variant="primary",
            size="lg"
        )

        clear_btn = gr.ClearButton(
            value="🗑️ Clear All",
            size="lg"
        )

    gr.HTML("<br>")

    result_box = gr.Textbox(
        label="📋 AI Assessment Result",
        placeholder="Prediction results will appear here...",
        lines=8,
        interactive=False,
        elem_classes="result-box"
    )

    gr.HTML("""

<div class="section">

<div class="section-title">

📌 Understanding the Prediction

</div>

<div class="section-text">

<b>🟢 BENIGN</b>

<br><br>

The analysed tumour characteristics suggest that the tumour
is likely to be non-cancerous.

Regular medical follow-up is still recommended.

<br><br>

<hr>

<br>

<b>🔴 MALIGNANT</b>

<br><br>

The analysed tumour characteristics indicate a high
probability of breast cancer.

Please consult a qualified oncologist or healthcare
professional for further clinical evaluation.

</div>

</div>

""")
