import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import cv2
from PIL import Image, ImageOps
from tensorflow.keras.models import load_model

# ------------------------------------------------------------------
# Page configuration
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Traffic Sign Recognition",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ------------------------------------------------------------------
# 43 traffic sign classes
# ------------------------------------------------------------------
classes = {
    0: "Speed limit (20 km/h)",
    1: "Speed limit (30 km/h)",
    2: "Speed limit (50 km/h)",
    3: "Speed limit (60 km/h)",
    4: "Speed limit (70 km/h)",
    5: "Speed limit (80 km/h)",
    6: "End of speed limit (80 km/h)",
    7: "Speed limit (100 km/h)",
    8: "Speed limit (120 km/h)",
    9: "No passing",
    10: "No passing vehicles over 3.5 tons",
    11: "Right-of-way at intersection",
    12: "Priority road",
    13: "Yield",
    14: "Stop",
    15: "No vehicles",
    16: "Vehicles over 3.5 tons prohibited",
    17: "No entry",
    18: "General caution",
    19: "Dangerous curve left",
    20: "Dangerous curve right",
    21: "Double curve",
    22: "Bumpy road",
    23: "Slippery road",
    24: "Road narrows on the right",
    25: "Road work",
    26: "Traffic signals",
    27: "Pedestrians",
    28: "Children crossing",
    29: "Bicycles crossing",
    30: "Beware of ice or snow",
    31: "Wild animals crossing",
    32: "End of speed and passing limits",
    33: "Turn right ahead",
    34: "Turn left ahead",
    35: "Ahead only",
    36: "Go straight or right",
    37: "Go straight or left",
    38: "Keep right",
    39: "Keep left",
    40: "Roundabout mandatory",
    41: "End of no passing",
    42: "End of no passing vehicles over 3.5 tons",
}

# ------------------------------------------------------------------
# Model (cached)
# ------------------------------------------------------------------
@st.cache_resource
def load_traffic_model():
    return load_model("traffic_sign_model.keras")


model = load_traffic_model()


def predict_traffic_sign(pil_image):
    image = pil_image.convert("RGB")
    image_array = np.array(image)

    resized_image = cv2.resize(image_array, (32, 32))
    normalized_image = resized_image.astype("float32") / 255.0
    input_batch = np.expand_dims(normalized_image, axis=0)

    predictions = model.predict(input_batch, verbose=0)[0]
    top_3_indices = np.argsort(predictions)[::-1][:3]

    return top_3_indices, predictions


# ------------------------------------------------------------------
# Input method cards (exactly two)
# ------------------------------------------------------------------
METHODS = {
    "upload": {
        "icon": "🖼️",
        "title": "Upload Image",
        "desc": "Upload a clear traffic sign photo directly from your device in JPG, PNG, or PPM format for instant high-accuracy classification.",
        "badge": "File Upload",
        "bg": "rgba(59, 130, 246, 0.15)",
        "fg": "#93C5FD",
        "border": "rgba(59, 130, 246, 0.35)",
    },
    "camera": {
        "icon": "📷",
        "title": "Live Camera",
        "desc": "Activate your device camera to capture and analyze traffic signs in real time with instant AI-powered prediction feedback.",
        "badge": "Real-Time",
        "bg": "rgba(16, 185, 129, 0.15)",
        "fg": "#34D399",
        "border": "rgba(16, 185, 129, 0.35)",
    },
}

if "method" not in st.session_state:
    st.session_state.method = None
if "selected_image" not in st.session_state:
    st.session_state.selected_image = None
if "image_name" not in st.session_state:
    st.session_state.image_name = None
if "widget_nonce" not in st.session_state:
    st.session_state.widget_nonce = 0


def select_method(key):
    if st.session_state.method != key:
        st.session_state.selected_image = None
        st.session_state.image_name = None
        st.session_state.widget_nonce += 1
    st.session_state.method = key


def clear_image():
    st.session_state.selected_image = None
    st.session_state.image_name = None
    st.session_state.widget_nonce += 1


# ------------------------------------------------------------------
# Styling
# ------------------------------------------------------------------
selected_css = ""
if st.session_state.method:
    selected_css = f"""
    .st-key-card_{st.session_state.method} {{
        border-color: #10B981 !important;
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.12) 0%, rgba(5, 150, 105, 0.05) 100%), #131823 !important;
        box-shadow: 0 0 24px rgba(16, 185, 129, 0.18) !important;
        transform: translateY(0);
    }}
    """

st.markdown(
    f"""
    <style>
    #MainMenu, footer, header, [data-testid="stToolbar"], [data-testid="stDecoration"] {{visibility: hidden; height: 0;}}

    /* Hide heading anchor / chain icons */
    a.header-anchor,
    [data-testid="stHeaderActionElements"],
    h1 a, h2 a, h3 a, h4 a {{display: none !important;}}

    .stApp {{background: #0A0D12;}}
    .stApp, .stApp p, .stApp label, .stApp li {{color: #E5E7EB;}}

    /* Main Container & Bottom Footer Alignment */
    .block-container,
    [data-testid="stMainBlockContainer"] {{
        width: 100% !important;
        max-width: 1100px !important;
        margin-left: auto !important;
        margin-right: auto !important;
        padding-top: 1.2rem !important;
        padding-bottom: 0 !important;
        display: flex !important;
        flex-direction: column !important;
        min-height: 96vh !important;
    }}
    .block-container > [data-testid="stVerticalBlockBorderWrapper"],
    .block-container > [data-testid="stVerticalBlockBorderWrapper"] > [data-testid="stVerticalBlock"],
    .block-container > [data-testid="stVerticalBlock"],
    [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlockBorderWrapper"],
    [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlockBorderWrapper"] > [data-testid="stVerticalBlock"],
    [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] {{
        flex: 1 1 auto !important;
        display: flex !important;
        flex-direction: column !important;
    }}

    /* Standard Divider Styling */
    [data-testid="stDivider"] hr {{
        border: none !important;
        border-top: 1px solid #1E2536 !important;
        margin: 18px 0 22px 0 !important;
    }}

    /* Header - Traffic Signal Green Glassmorphism */
    .hero {{
        width: 100%;
        box-sizing: border-box;
        background:
            linear-gradient(
                90deg,
                rgba(16, 185, 129, 0.18) 0%,
                rgba(5, 150, 105, 0.16) 50%,
                rgba(16, 185, 129, 0.08) 100%
            ),
            #0B1215;
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(16, 185, 129, 0.3);
        border-radius: 16px;
        padding: 26px 20px;
        text-align: center;
        margin-bottom: 4px;
        box-shadow:
            0 10px 32px rgba(0, 0, 0, 0.48),
            0 0 24px rgba(16, 185, 129, 0.08),
            inset 0 1px 0 rgba(255, 255, 255, 0.06);
    }}
    .hero h1 {{
        margin: 0;
        padding: 0;
        font-size: 2rem;
        font-weight: 800;
        color: #FFFFFF !important;
        letter-spacing: -0.01em;
    }}
    .hero p {{
        margin: 8px 0 0 0;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
        font-size: clamp(.68rem, 1.4vw, .95rem);
        color: #94A3B8 !important;
    }}

    .section-title {{font-size: 1.1rem; font-weight: 700; margin: 0 0 14px 0; color: #F3F4F6;}}

    /* Input Method Cards */
    [class*="st-key-card_"] {{
        background: #131823;
        border: 1.5px solid #252D3F;
        border-radius: 12px;
        padding: 18px 18px 14px 18px;
        min-height: 205px;
        transform: translateY(0);
        transition: all 0.25s ease;
    }}
    {selected_css}
    [class*="st-key-card_"]:hover {{
        border-color: #10B981 !important;
        box-shadow: 0 8px 24px rgba(16, 185, 129, 0.15) !important;
        transform: translateY(-4px) !important;
    }}

    .card-top-row {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 12px;
        margin-bottom: 14px;
    }}
    .card-title-group {{
        display: flex;
        align-items: center;
        gap: 12px;
        min-width: 0;
    }}
    .icon-box {{
        width: 42px;
        height: 42px;
        border-radius: 10px;
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.09);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.35rem;
        line-height: 1;
        flex-shrink: 0;
    }}
    .card-title {{
        font-size: 1.12rem;
        font-weight: 700;
        color: #F9FAFB;
        margin: 0;
        line-height: 1.25;
    }}
    .pill {{
        display: inline-block;
        padding: 3px 11px;
        border-radius: 999px;
        font-size: .7rem;
        font-weight: 700;
        letter-spacing: .3px;
        white-space: nowrap;
        flex-shrink: 0;
    }}
    .card-desc {{
        font-size: .86rem;
        color: #9CA3AF !important;
        line-height: 1.52;
        min-height: 44px;
        margin-bottom: 18px;
    }}

    /* Buttons */
    .stButton > button {{
        width: 100%;
        background: #1E2536;
        color: #E5E7EB;
        border: 1px solid #2C3650;
        border-radius: 10px;
        font-weight: 600;
        transition: all .2s ease;
    }}
    .stButton > button:hover {{
        background: #252D42;
        border-color: #3A4560;
        color: #FFFFFF;
    }}
    .stButton > button[kind="primary"],
    .stButton > button[data-testid="stBaseButton-primary"] {{
        background: rgba(16, 185, 129, 0.22);
        border: 1.5px solid #10B981;
        color: #ECFDF5;
        font-weight: 700;
        box-shadow: 0 0 16px rgba(16, 185, 129, 0.22);
    }}
    .stButton > button[kind="primary"]:hover,
    .stButton > button[data-testid="stBaseButton-primary"]:hover {{
        background: rgba(16, 185, 129, 0.3);
        border-color: #34D399;
        color: #FFFFFF;
    }}

    /* Pre-selection Info Banner */
    .info-banner {{
        width: 100%;
        box-sizing: border-box;
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(16, 185, 129, 0.35);
        border-radius: 12px;
        padding: 15px 20px;
        display: flex;
        align-items: center;
        justify-content: center;
        text-align: center;
        color: #A7F3D0 !important;
        font-size: 0.92rem;
        font-weight: 500;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }}

    /* Left File Uploader Dropzone */
    [data-testid="stFileUploader"] {{
        width: 100% !important;
        margin: 0 !important;
        padding: 0 !important;
    }}
    [data-testid="stFileUploader"] > label[data-testid="stWidgetLabel"] {{
        display: none !important;
        height: 0 !important;
        margin: 0 !important;
        padding: 0 !important;
    }}
    .stApp [data-testid="stFileUploaderDropzone"],
    section[data-testid="stFileUploaderDropzone"] {{
        display: flex !important;
        flex-direction: column !important;
        justify-content: center !important;
        align-items: center !important;
        text-align: center !important;
        height: 220px !important;
        min-height: 220px !important;
        box-sizing: border-box !important;
        border-radius: 12px !important;
        background: #121522 !important;
        border: 1.5px dashed #3A415C !important;
        padding: 20px !important;
        margin: 0 !important;
        gap: 10px !important;
        transition: border-color .2s ease, background .2s ease;
    }}
    .stApp [data-testid="stFileUploaderDropzone"]:hover,
    section[data-testid="stFileUploaderDropzone"]:hover {{
        border-color: #10B981 !important;
        background: rgba(16, 185, 129, 0.04) !important;
    }}
    .stApp [data-testid="stFileUploaderDropzone"] > *,
    section[data-testid="stFileUploaderDropzone"] > * {{
        margin: 0 !important;
        flex: 0 0 auto !important;
    }}
    .stApp [data-testid="stFileUploaderDropzoneInstructions"],
    section[data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderDropzoneInstructions"],
    [data-testid="stFileUploaderDropzoneInstructions"] {{
        display: none !important;
    }}
    .stApp [data-testid="stFileUploaderDropzone"]::before,
    section[data-testid="stFileUploaderDropzone"]::before {{
        order: 1 !important;
        flex: 0 0 auto !important;
        content: "🖼️ Drag and drop or select a file";
        font-size: 0.88rem;
        font-weight: 600;
        color: #E5E7EB;
        line-height: 1.4;
        display: block !important;
        text-align: center !important;
        margin: 0 !important;
    }}
    .stApp [data-testid="stFileUploaderDropzone"] > button,
    .stApp [data-testid="stFileUploaderDropzone"] > span:has(button),
    .stApp [data-testid="stFileUploaderDropzone"] > div:has(button),
    section[data-testid="stFileUploaderDropzone"] > button,
    section[data-testid="stFileUploaderDropzone"] > span:has(button),
    section[data-testid="stFileUploaderDropzone"] > div:has(button) {{
        order: 2 !important;
        flex: 0 0 auto !important;
        display: flex !important;
        justify-content: center !important;
        align-items: center !important;
        margin: 0 !important;
    }}
    .stApp [data-testid="stFileUploaderDropzone"] button,
    section[data-testid="stFileUploaderDropzone"] button {{
        order: 2 !important;
        flex: 0 0 auto !important;
        background: #1C2333 !important;
        border: 1px solid #3A415C !important;
        border-radius: 8px !important;
        padding: 6px 20px !important;
        color: #F1F5F9 !important;
        font-size: 0.82rem !important;
        font-weight: 600 !important;
        margin: 0 !important;
    }}
    .stApp [data-testid="stFileUploaderDropzone"] button:hover,
    section[data-testid="stFileUploaderDropzone"] button:hover {{
        border-color: #10B981 !important;
        background: #232C40 !important;
    }}
    .stApp [data-testid="stFileUploaderDropzone"]::after,
    section[data-testid="stFileUploaderDropzone"]::after {{
        order: 3 !important;
        flex: 0 0 auto !important;
        content: "200MB per file • JPG, PNG, PPM";
        display: block !important;
        font-size: 12px !important;
        color: #9AA1B7 !important;
        text-align: center !important;
        margin-top: 2px !important;
        line-height: 1.35 !important;
    }}

    /* Native Streamlit Camera Input */
    [data-testid="stElementContainer"]:has([data-testid="stCameraInput"]) {{
        width: 100% !important;
        max-width: 100% !important;
        box-sizing: border-box !important;
        margin: 0 !important;
        padding: 0 !important;
    }}
    [data-testid="stElementContainer"]:has(iframe[height="0"]) {{
        display: none !important;
        height: 0 !important;
        margin: 0 !important;
        padding: 0 !important;
    }}
    [data-testid="stCameraInput"] {{
        width: 100% !important;
        max-width: 100% !important;
        height: 290px !important;
        min-height: 290px !important;
        max-height: 290px !important;
        box-sizing: border-box !important;
        background: #121522 !important;
        border: 1.5px dashed #3A415C !important;
        border-radius: 12px !important;
        padding: 10px !important;
        margin: 0 !important;
        display: flex !important;
        flex-direction: column !important;
        justify-content: space-between !important;
        align-items: stretch !important;
        position: relative !important;
        overflow: hidden !important;
    }}
    [data-testid="stCameraInput"] > label[data-testid="stWidgetLabel"] {{
        display: none !important;
        height: 0 !important;
        margin: 0 !important;
        padding: 0 !important;
    }}
    [data-testid="stCameraInput"] > div {{
        width: 100% !important;
        max-width: 100% !important;
        height: 100% !important;
        min-height: 0 !important;
        box-sizing: border-box !important;
        display: flex !important;
        flex-direction: column !important;
        justify-content: space-between !important;
        align-items: stretch !important;
        gap: 8px !important;
        margin: 0 !important;
        padding: 0 !important;
        position: relative !important;
        overflow: hidden !important;
    }}
    [data-testid="stCameraInput"] > div > div:first-child,
    [data-testid="stCameraInputWebcamComponent"] {{
        width: 100% !important;
        max-width: 100% !important;
        flex: 1 1 auto !important;
        min-height: 0 !important;
        box-sizing: border-box !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        border-radius: 8px !important;
        position: relative !important;
        overflow: hidden !important;
    }}
    [data-testid="stCameraInput"] video,
    [data-testid="stCameraInput"] img {{
        width: 100% !important;
        max-width: 100% !important;
        height: 100% !important;
        object-fit: cover !important;
        border-radius: 8px !important;
        background: #0B0D14 !important;
        display: block !important;
        transition: transform 0.25s ease !important;
    }}
    /* Native Streamlit camera switch button stays visible and interactive. */
    .stApp [data-testid="stCameraInput"] [data-testid="stCameraInputSwitchButton"] {{
        position: static !important;
        transform: none !important;
        opacity: 1 !important;
        visibility: visible !important;
        pointer-events: auto !important;
        width: 42px !important;
        min-width: 42px !important;
        box-sizing: border-box !important;
        margin: 0 !important;
    }}

    /* Take Photo and the REAL native Switch Camera button share one row. */
    .stApp [data-testid="stCameraInput"] .tsr-cam-btn-row {{
        display: flex !important;
        flex-direction: row !important;
        gap: 8px !important;
        width: 100% !important;
        max-width: 100% !important;
        box-sizing: border-box !important;
        align-items: stretch !important;
        margin: 0 !important;
        padding: 0 !important;
        flex: 0 0 auto !important;
        overflow: visible !important;
    }}
    .stApp [data-testid="stCameraInput"] .tsr-cam-btn-row > button {{
        position: static !important;
        transform: none !important;
        box-sizing: border-box !important;
        margin: 0 !important;
        height: 38px !important;
        min-height: 38px !important;
        max-height: 38px !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        padding: 0 8px !important;
        border-radius: 8px !important;
        font-size: 0.78rem !important;
        font-weight: 700 !important;
        white-space: nowrap !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
        cursor: pointer !important;
    }}
    .stApp [data-testid="stCameraInput"] .tsr-cam-btn-row > button[data-testid="stCameraInputButton"] {{
        flex: 1 1 auto !important;
        width: auto !important;
        min-width: 0 !important;
        height: 38px !important;
        background: rgba(16, 185, 129, 0.22) !important;
        border: 1px solid #10B981 !important;
        color: #ECFDF5 !important;
        box-shadow: 0 0 16px rgba(16, 185, 129, 0.22) !important;
    }}
    .stApp [data-testid="stCameraInput"] .tsr-cam-btn-row > button[data-testid="stCameraInputSwitchButton"],
    .stApp [data-testid="stCameraInput"] .tsr-cam-btn-row > button.tsr-switch-camera-fallback {{
        position: static !important;
        transform: none !important;
        opacity: 1 !important;
        visibility: visible !important;
        pointer-events: auto !important;
        flex: 0 0 42px !important;
        width: 42px !important;
        min-width: 42px !important;
        max-width: 42px !important;
        height: 38px !important;
        min-height: 38px !important;
        max-height: 38px !important;
        padding: 0 !important;
        background: #161D2E !important;
        border: 1px solid #2E384D !important;
        border-radius: 8px !important;
        color: #E5E7EB !important;
        fill: #E5E7EB !important;
        box-shadow: none !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
    }}
    .stApp [data-testid="stCameraInput"] .tsr-cam-btn-row > button[data-testid="stCameraInputSwitchButton"] svg,
    .stApp [data-testid="stCameraInput"] .tsr-cam-btn-row > button[data-testid="stCameraInputSwitchButton"] svg path {{
        fill: #E5E7EB !important;
        color: #E5E7EB !important;
    }}
    .stApp [data-testid="stCameraInput"] .tsr-cam-btn-row > button[data-testid="stCameraInputSwitchButton"] svg {{
        display: block !important;
        margin: 0 auto !important;
    }}
    /* Fallback (single-camera devices) has only text: hide it and draw the same kind of icon */
    .stApp [data-testid="stCameraInput"] .tsr-cam-btn-row > button.tsr-switch-camera-fallback {{
        font-size: 0 !important;
    }}
    .stApp [data-testid="stCameraInput"] .tsr-cam-btn-row > button.tsr-switch-camera-fallback::before {{
        content: "";
        display: block;
        width: 18px;
        height: 18px;
        background: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='18' height='18' viewBox='0 0 24 24' fill='none' stroke='%23E5E7EB' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M21 12a9 9 0 0 0-15-6.7L3 8'/%3E%3Cpath d='M3 3v5h5'/%3E%3Cpath d='M3 12a9 9 0 0 0 15 6.7l3-2.7'/%3E%3Cpath d='M16 16h5v5'/%3E%3C/svg%3E") center / contain no-repeat;
    }}
    .stApp [data-testid="stCameraInput"] .tsr-cam-btn-row > button:hover {{
        position: static !important;
        transform: none !important;
    }}
    .stApp [data-testid="stCameraInput"] .tsr-cam-btn-row > button[data-testid="stCameraInputSwitchButton"]:hover,
    .stApp [data-testid="stCameraInput"] .tsr-cam-btn-row > button.tsr-switch-camera-fallback:hover {{
        border-color: #10B981 !important;
    }}
    .stApp [data-testid="stCameraInput"] .tsr-cam-btn-row > button.tsr-switch-camera-fallback:disabled {{
        opacity: 0.72 !important;
        cursor: not-allowed !important;
    }}

    [data-testid="stHorizontalBlock"]:has([data-testid="stCameraInput"]) .empty-state {{
        height: 290px !important;
        min-height: 290px !important;
        max-height: 290px !important;
    }}

    /* Left Framed Preview Card */
    .st-key-preview,
    .preview {{
        width: 100% !important;
        height: 290px !important;
        min-height: 290px !important;
        max-height: 290px !important;
        background: #131823;
        border: 1px solid #252D3F;
        border-radius: 12px;
        padding: 12px !important;
        box-sizing: border-box;
        display: flex !important;
        flex-direction: column !important;
        justify-content: space-between !important;
        align-items: center !important;
        text-align: center !important;
        gap: 6px;
        overflow: hidden;
    }}
    .st-key-preview > [data-testid="stVerticalBlockBorderWrapper"],
    .st-key-preview > [data-testid="stVerticalBlockBorderWrapper"] > [data-testid="stVerticalBlock"],
    .st-key-preview > [data-testid="stVerticalBlock"] {{
        width: 100% !important;
        height: 100% !important;
        display: flex !important;
        flex-direction: column !important;
        justify-content: space-between !important;
        align-items: center !important;
        text-align: center !important;
        gap: 6px !important;
    }}
    .st-key-preview [data-testid="stElementContainer"] {{
        width: 100% !important;
        margin: 0 !important;
        padding: 0 !important;
        display: flex !important;
        flex-direction: column !important;
        align-items: center !important;
        text-align: center !important;
        overflow: visible !important;
    }}
    .st-key-preview [data-testid="stElementContainer"]:has([data-testid="stImage"]),
    .st-key-preview [data-testid="stImage"],
    .st-key-preview [data-testid="stImage"] > div,
    .st-key-preview [data-testid="stImageContainer"],
    .st-key-preview [data-testid="stFullScreenFrame"] {{
        width: 100% !important;
        min-width: 100% !important;
        max-width: 100% !important;
        height: 170px !important;
        min-height: 170px !important;
        max-height: 170px !important;
        display: flex !important;
        justify-content: center !important;
        align-items: center !important;
        margin: 0 auto !important;
        padding: 0 !important;
        box-sizing: border-box !important;
        border-radius: 10px !important;
        overflow: hidden !important;
    }}
    .st-key-preview [data-testid="stImage"] button,
    .st-key-preview [data-testid="StyledFullScreenButton"] {{
        display: none !important;
    }}
    .st-key-preview [data-testid="stImage"] img {{
        width: 100% !important;
        min-width: 100% !important;
        max-width: 100% !important;
        height: 170px !important;
        min-height: 170px !important;
        max-height: 170px !important;
        object-fit: cover !important;
        border-radius: 10px !important;
        background: #0B0D14 !important;
        display: block !important;
        margin: 0 auto !important;
    }}
    .st-key-preview .stButton > button {{
        height: 36px !important;
        min-height: 36px !important;
        padding: 0 12px !important;
        margin: 0 !important;
        box-sizing: border-box !important;
    }}
    .preview-meta {{
        width: 100% !important;
        display: flex !important;
        flex-direction: column !important;
        align-items: center !important;
        justify-content: center !important;
        text-align: center !important;
        gap: 2px;
        padding: 0 !important;
        margin: 0 !important;
        overflow: visible !important;
    }}
    .preview-name {{
        width: 100%;
        color: #E5E7EB !important;
        font-size: 0.80rem;
        font-weight: 600;
        line-height: 1.25;
        text-align: center !important;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }}
    .preview-dims {{
        width: 100%;
        color: #94A3B8 !important;
        font-size: 0.72rem;
        line-height: 1.25;
        text-align: center !important;
        white-space: nowrap;
        overflow: visible !important;
    }}

    /* Right Empty State */
    .empty-state {{
        height: 220px !important;
        min-height: 220px !important;
        box-sizing: border-box !important;
        border-radius: 12px !important;
        background: #121522 !important;
        border: 1.5px dashed #3A415C !important;
        padding: 20px 16px !important;
        margin: 0 !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        text-align: center !important;
        color: #94A3B8 !important;
        font-size: 0.92rem;
        font-weight: 500;
    }}
    .result-card {{
        height: 290px !important;
        min-height: 290px !important;
        background: #131823;
        border: 1px solid #252D3F;
        border-radius: 12px;
        padding: 20px 22px;
        box-sizing: border-box;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        gap: 14px;
    }}
    .pred-label {{font-size: .72rem; text-transform: uppercase; letter-spacing: 1px; color: #9CA3AF !important;}}
    .pred-name {{font-size: 1.25rem; font-weight: 800; margin: 0 0 10px 0; line-height: 1.25; color: #F9FAFB;}}
    .conf-row {{display: flex; align-items: baseline; gap: 10px;}}
    .conf-value {{font-size: 2.3rem; font-weight: 800; line-height: 1; color: #10B981 !important;}}
    .bar-row {{margin-top: 11px;}}
    .bar-head {{display: flex; justify-content: space-between; gap: 10px; font-size: .82rem; margin-bottom: 4px;}}
    .bar-bg {{background: #1E2536; border-radius: 999px; height: 8px; overflow: visible;}}
    .bar-fill {{height: 100%; border-radius: 999px;}}

    /* Bottom Footer Wrapper */
    [data-testid="stElementContainer"]:has(.footer-wrapper) {{
        margin-top: auto !important;
    }}
    .footer-wrapper {{
        margin-top: auto;
        padding-top: 24px;
        width: 100%;
    }}
    .footer-thin-line {{
        width: 100%;
        height: 0;
        border: none;
        border-top: 1px solid #1E2536;
        margin: 0;
    }}
    .footer {{
        padding-top: 1.5rem;
        padding-bottom: 1.5rem;
        margin: 0;
        display: flex;
        justify-content: center;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
        font-size: .82rem;
        color: #8b949e;
    }}
    .footer .copy {{color: #8b949e !important;}}
    .footer .sep {{color: #8b949e !important;}}
    .footer a.gh {{
        display: inline-flex; align-items: center; gap: 8px;
        background: #161b22; border: 1px solid #30363d; border-radius: 999px;
        padding: 5px 14px 5px 11px; color: #FFFFFF !important; font-weight: 600;
        text-decoration: none; transition: border-color .2s, background .2s;
    }}
    .footer a.gh:hover {{background: #1c2230; border-color: #4b5563; color: #FFFFFF !important;}}
    .footer a.gh svg {{fill: #FFFFFF; display: block;}}

    /* Desktop Single-Line Protection */
    @media (min-width: 769px) {{
        .hero p {{
            white-space: nowrap !important;
            overflow: hidden !important;
            text-overflow: ellipsis !important;
        }}
        .info-banner {{
            white-space: nowrap !important;
            overflow: hidden !important;
            text-overflow: ellipsis !important;
        }}
    }}

    /* Tablet & Mobile Responsive Layout */
    @media (max-width: 768px) {{
        .block-container,
        [data-testid="stMainBlockContainer"] {{
            padding-left: 1rem !important;
            padding-right: 1rem !important;
            padding-top: 0.9rem !important;
        }}
        .hero {{
            padding: 20px 16px !important;
        }}
        .hero h1 {{
            font-size: 1.55rem !important;
        }}
        .hero p {{
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
            font-size: 0.88rem !important;
            line-height: 1.45 !important;
        }}
        .info-banner {{
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
            font-size: 0.88rem !important;
            line-height: 1.45 !important;
            padding: 14px 16px !important;
        }}
        [data-testid="stHorizontalBlock"] {{
            gap: 14px !important;
        }}
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
        [data-testid="stHorizontalBlock"] > [data-testid="column"] {{
            margin-bottom: 14px !important;
        }}
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child,
        [data-testid="stHorizontalBlock"] > [data-testid="column"]:last-child {{
            margin-bottom: 0 !important;
        }}
        [class*="st-key-card_"] {{
            padding: 16px !important;
            min-height: auto !important;
        }}
        .card-desc {{
            min-height: auto !important;
            margin-bottom: 14px !important;
        }}
        .st-key-preview,
        .preview {{
            padding: 14px !important;
            margin-bottom: 14px !important;
        }}
        [data-testid="stCameraInput"] {{
            width: 100% !important;
            max-width: 100% !important;
            box-sizing: border-box !important;
            margin-bottom: 14px !important;
        }}
        .empty-state,
        [data-testid="stHorizontalBlock"]:has([data-testid="stCameraInput"]) .empty-state {{
            min-height: 160px !important;
            height: auto !important;
            max-height: none !important;
            padding: 24px 16px !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            text-align: center !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
            line-height: 1.45 !important;
        }}
        .result-card {{
            height: auto !important;
            min-height: 290px !important;
            padding: 18px 16px !important;
        }}
        .pred-name {{
            font-size: 1.12rem !important;
        }}
        .conf-value {{
            font-size: 1.95rem !important;
        }}
        .stApp [data-testid="stCameraInput"] .tsr-cam-btn-row {{
            flex-direction: row !important;
            gap: 8px !important;
            width: 100% !important;
        }}
        .stApp [data-testid="stCameraInput"] .tsr-cam-btn-row > button {{
            position: static !important;
            transform: none !important;
        }}
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# 1) Header + Standard Divider
# ------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>🚦 Traffic Sign Recognition</h1>
        <p>Choose an input method, upload a traffic sign image, and explore AI predictions across 43 classes.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.divider()

# ------------------------------------------------------------------
# 2) Input Method Selection Cards
# ------------------------------------------------------------------
st.markdown('<div class="section-title">1. Choose an input method</div>', unsafe_allow_html=True)

cols = st.columns(2, gap="medium")
for col, (key, m) in zip(cols, METHODS.items()):
    is_selected = st.session_state.method == key
    with col:
        with st.container(key=f"card_{key}"):
            st.markdown(
                f"""
                <div class="card-top-row">
                    <div class="card-title-group">
                        <div class="icon-box">{m['icon']}</div>
                        <div class="card-title">{m['title']}</div>
                    </div>
                    <span class="pill" style="background:{m['bg']}; color:{m['fg']}; border:1px solid {m['border']}">{m['badge']}</span>
                </div>
                <div class="card-desc">{m['desc']}</div>
                """,
                unsafe_allow_html=True,
            )
            st.button(
                "✓ Selected" if is_selected else "Select",
                key=f"btn_{key}",
                on_click=select_method,
                args=(key,),
                type="primary" if is_selected else "secondary",
                use_container_width=True,
            )

# ------------------------------------------------------------------
# 3) Pre-Selection Info Banner OR Active 1 : 2.4 Workspace
# ------------------------------------------------------------------
st.divider()
method = st.session_state.method

if method is None:
    st.markdown(
        '<div class="info-banner">👆 Select Upload Image or Live Camera above to get started.</div>',
        unsafe_allow_html=True,
    )
else:
    step2_title = (
        "2. Upload Image & AI Prediction"
        if method == "upload"
        else "2. Live Camera & AI Prediction"
    )
    st.markdown(f'<div class="section-title">{step2_title}</div>', unsafe_allow_html=True)

    col_left, col_right = st.columns([1, 2.4], gap="medium")

    with col_left:
        if st.session_state.selected_image is not None:
            img = st.session_state.selected_image
            w, h = img.size
            img_name = st.session_state.image_name or "traffic_sign.png"

            with st.container(key="preview"):
                st.image(img, use_container_width=True)
                st.markdown(
                    f'<div class="preview-meta">'
                    f'<div class="preview-name" title="{img_name}">{img_name}</div>'
                    f'<div class="preview-dims">{w}×{h} px</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                st.button(
                    "🔄 Change Image",
                    key="change_btn",
                    on_click=clear_image,
                    use_container_width=True,
                )
        elif method == "upload":
            uploaded_file = st.file_uploader(
                "Choose a traffic sign image",
                type=["jpg", "jpeg", "png", "ppm"],
                key=f"uploader_{st.session_state.widget_nonce}",
                label_visibility="collapsed",
            )
            if uploaded_file is not None:
                st.session_state.selected_image = ImageOps.exif_transpose(
                    Image.open(uploaded_file)
                ).convert("RGB")
                st.session_state.image_name = uploaded_file.name
                st.rerun()
        else:
            camera_photo = st.camera_input(
                "Camera",
                key=f"camera_{st.session_state.widget_nonce}",
                label_visibility="collapsed",
            )
            components.html(
                """
                <script>
                (function() {
                    const doc = window.parent.document;
                    const cameraSelector = '[data-testid="stCameraInput"]';
                    const takePhotoSelector = '[data-testid="stCameraInputButton"]';
                    const nativeSwitchSelector = '[data-testid="stCameraInputSwitchButton"]';

                    let observer = null;
                    let fallbackTimer = null;

                    function createFallbackButton(row) {
                        if (row.querySelector('.tsr-switch-camera-fallback')) return;

                        const fallback = doc.createElement('button');
                        fallback.type = 'button';
                        fallback.className = 'tsr-switch-camera-fallback';
                        fallback.textContent = 'Switch Camera';
                        fallback.disabled = true;
                        fallback.setAttribute('aria-label', 'Camera switching is not available on this device');
                        fallback.title = 'This device does not expose another camera to Streamlit.';
                        row.appendChild(fallback);
                    }

                    function ensureCameraControls(retries) {
                        const cam = doc.querySelector(cameraSelector);

                        if (!cam) {
                            if (retries > 0) {
                                setTimeout(() => ensureCameraControls(retries - 1), 150);
                            }
                            return;
                        }

                        const inner = cam.querySelector(':scope > div');
                        const takePhotoBtn = cam.querySelector(takePhotoSelector);

                        if (!inner || !takePhotoBtn) {
                            if (retries > 0) {
                                setTimeout(() => ensureCameraControls(retries - 1), 150);
                            }
                            return;
                        }

                        let row = cam.querySelector('.tsr-cam-btn-row');

                        if (!row) {
                            row = doc.createElement('div');
                            row.className = 'tsr-cam-btn-row';

                            const webcam = cam.querySelector(
                                '[data-testid="stCameraInputWebcamComponent"]'
                            ) || inner.firstElementChild;

                            if (webcam && webcam.parentElement === inner) {
                                webcam.insertAdjacentElement('afterend', row);
                            } else {
                                inner.appendChild(row);
                            }
                        }

                        // Move the original Take Photo button into the shared row.
                        if (takePhotoBtn.parentElement !== row) {
                            row.appendChild(takePhotoBtn);
                        }

                        // Prefer Streamlit's own native camera-switch control.
                        const nativeSwitchBtn = cam.querySelector(nativeSwitchSelector);

                        if (nativeSwitchBtn) {
                            // Remove a single-camera fallback if the native control appears later.
                            const fallback = row.querySelector('.tsr-switch-camera-fallback');
                            if (fallback) fallback.remove();

                            nativeSwitchBtn.classList.add('tsr-native-switch-camera');
                            nativeSwitchBtn.setAttribute('aria-label', 'Switch Camera');
                            nativeSwitchBtn.removeAttribute('title');

                            // Moving the original DOM element preserves Streamlit's own click handler.
                            if (nativeSwitchBtn.parentElement !== row) {
                                row.appendChild(nativeSwitchBtn);
                            }
                        } else if (retries <= 0) {
                            // Only show a disabled fallback when Streamlit provides no switch control.
                            createFallbackButton(row);
                        } else if (!fallbackTimer) {
                            // Give Streamlit time to add its native switch control after camera startup.
                            fallbackTimer = setTimeout(() => {
                                fallbackTimer = null;
                                ensureCameraControls(retries - 1);
                            }, 150);
                        }

                        // Watch for the native switch button if the camera initializes asynchronously.
                        if (!observer) {
                            observer = new MutationObserver(() => {
                                const currentCam = doc.querySelector(cameraSelector);
                                if (!currentCam) return;

                                const currentRow = currentCam.querySelector('.tsr-cam-btn-row');
                                const currentNative = currentCam.querySelector(nativeSwitchSelector);

                                if (currentRow && currentNative) {
                                    const fallback = currentRow.querySelector('.tsr-switch-camera-fallback');
                                    if (fallback) fallback.remove();

                                    currentNative.classList.add('tsr-native-switch-camera');
                                    currentNative.setAttribute('aria-label', 'Switch Camera');
                                    currentNative.removeAttribute('title');

                                    if (currentNative.parentElement !== currentRow) {
                                        currentRow.appendChild(currentNative);
                                    }
                                }
                            });

                            observer.observe(cam, {
                                childList: true,
                                subtree: true
                            });
                        }
                    }

                    ensureCameraControls(20);
                })();
                </script>
                """,
                height=0,
            )
            if camera_photo is not None:
                st.session_state.selected_image = ImageOps.exif_transpose(
                    Image.open(camera_photo)
                ).convert("RGB")
                st.session_state.image_name = camera_photo.name or "camera_capture.jpg"
                st.rerun()

    with col_right:
        if st.session_state.selected_image is not None:
            top_3_indices, predictions = predict_traffic_sign(
                st.session_state.selected_image
            )
            best_class_id = int(top_3_indices[0])
            best_class_name = classes[best_class_id]
            confidence = float(predictions[best_class_id]) * 100

            bar_styles = [
                ("linear-gradient(90deg, #10B981, #00FF88)", "0 0 8px rgba(16, 185, 129, 0.5)"),
                ("linear-gradient(90deg, #FACC15, #FFE600)", "0 0 8px rgba(250, 204, 21, 0.5)"),
                ("linear-gradient(90deg, #EF4444, #FF3B3B)", "0 0 8px rgba(239, 68, 68, 0.5)"),
            ]
            bars_list = []
            for rank, idx in enumerate(top_3_indices):
                prob = float(predictions[idx]) * 100
                bar_bg_color, bar_shadow = bar_styles[rank]
                bars_list.append(
                    f'<div class="bar-row">'
                    f'<div class="bar-head"><span>{rank + 1}. {classes[int(idx)]}</span><b>{prob:.2f}%</b></div>'
                    f'<div class="bar-bg"><div class="bar-fill" style="width:{min(max(prob, 1), 100):.1f}%; background:{bar_bg_color}; box-shadow:{bar_shadow};"></div></div>'
                    f'</div>'
                )
            bars_html = "".join(bars_list)

            result_html = (
                f'<div class="result-card">'
                f'<div>'
                f'<div class="pred-name">{best_class_name}</div>'
                f'<div class="conf-row">'
                f'<span class="conf-value">{confidence:.2f}%</span>'
                f'<span class="pred-label">Confidence Score</span>'
                f'</div>'
                f'</div>'
                f'<div>'
                f'<span class="pred-label">Top 3 Probabilities</span>'
                f'{bars_html}'
                f'</div>'
                f'</div>'
            )
            st.markdown(result_html, unsafe_allow_html=True)
        else:
            st.markdown(
                '<div class="empty-state">🖼️ Upload an image or use the camera to view predictions.</div>',
                unsafe_allow_html=True,
            )

# ------------------------------------------------------------------
# 4) Footer (Single .footer-thin-line, Anchored to Bottom)
# ------------------------------------------------------------------
st.markdown(
    """
    <div class="footer-wrapper">
        <div class="footer-thin-line"></div>
        <div class="footer">
            <span class="copy">© 2026 Mustafa Can Seyhan. All rights reserved.</span>
            <span class="sep">•</span>
            <a class="gh" href="https://github.com/mustafa-can-s-tech" target="_blank" rel="noopener noreferrer">
                <svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true">
                    <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/>
                </svg>
                <span>mustafa-can-s-tech</span>
            </a>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)