import io
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pywt
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image
from skimage.feature import graycomatrix, graycoprops

st.set_page_config(
    page_title="Pomegranate Wavelet Analysis",
    page_icon="🍎",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- WHITE THEME ----------------
st.markdown("""
<style>
.stApp { background: #f5f7fb; color: #243047; }
[data-testid="stHeader"] { background: rgba(245,247,251,0.95); }
[data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid #e2e8f0; }
h1, h2, h3 { color: #172554 !important; }
p, label, span, div { color: #334155; }
.stButton > button, .stDownloadButton > button {
    background: #2563eb; color: #ffffff; border: 0;
    border-radius: 8px; padding: 0.55rem 1rem;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background: #1d4ed8; color: #ffffff; border: 0;
}
div[data-testid="stFileUploader"] {
    background: #ffffff; border: 1px dashed #cbd5e1;
    border-radius: 12px; padding: 12px;
}
div[data-testid="stExpander"] {
    background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px;
}
[data-testid="stDataFrame"] { background: #ffffff; }
.block-container { padding-top: 2rem; }
</style>
""", unsafe_allow_html=True)

# ---------------- HELPERS ----------------
def pil_to_rgb(image):
    return np.array(image.convert("RGB"))

def to_gray(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

def normalize_u8(arr):
    arr = np.asarray(arr, dtype=np.float32)
    lo, hi = np.min(arr), np.max(arr)
    if hi - lo < 1e-8:
        return np.zeros(arr.shape, dtype=np.uint8)
    return np.clip((arr - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)

def plot_image(image, title, cmap=None, figsize=(5, 4)):
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(image, cmap=cmap)
    ax.set_title(title, fontsize=11)
    ax.axis("off")
    fig.tight_layout()
    return fig

def read_images_from_zip(uploaded_zip):
    images = []
    with zipfile.ZipFile(uploaded_zip) as zf:
        for name in zf.namelist():
            suffix = Path(name).suffix.lower()
            if suffix not in [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]:
                continue
            if name.endswith("/"):
                continue
            try:
                raw = zf.read(name)
                image = Image.open(io.BytesIO(raw)).convert("RGB")
                images.append((name, image.copy()))
            except Exception:
                pass
    return images

# ---------------- SIDEBAR ----------------
st.sidebar.title("🍎 Pomegranate DIP")
st.sidebar.caption("Wavelet-based image processing dashboard")
page = st.sidebar.radio(
    "Project modules",
    [
        "Project Overview",
        "1. Image Acquisition",
        "2. Preprocessing",
        "3. Wavelet Analysis",
        "4. Image Segmentation",
        "5. Feature Extraction",
        "6. Results & Export"
    ]
)

st.title("Pomegranate Wavelet-Based Image Processing")
st.caption("Digital Image Processing project | Interactive Streamlit dashboard")

if "images" not in st.session_state:
    st.session_state.images = []
if "selected_image" not in st.session_state:
    st.session_state.selected_image = 0
if "processed_image" not in st.session_state:
    st.session_state.processed_image = None

# ---------------- OVERVIEW ----------------
if page == "Project Overview":
    st.subheader("Project Overview")
    st.write(
        "This dashboard demonstrates digital image processing techniques on "
        "pomegranate fruit images. It includes image acquisition, preprocessing, "
        "2D discrete wavelet transform, segmentation, texture/colour feature "
        "extraction, and export of processed outputs."
    )
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Project workflow")
        st.markdown(
            "1. Acquire pomegranate images\n"
            "2. Preprocess and enhance images\n"
            "3. Apply 2D Discrete Wavelet Transform (DWT)\n"
            "4. Segment regions of interest\n"
            "5. Extract texture and colour features\n"
            "6. Preview and export results"
        )
    with c2:
        st.markdown("#### Dataset")
        st.write(
            "Upload your original pomegranate image archive (`.zip`) in the "
            "Image Acquisition module. The archive can contain class folders "
            "or images in a single folder."
        )
        st.info("The dashboard applies wavelet transforms to the original images. "
                "The dataset does not need to contain precomputed wavelet subbands.")

    st.markdown("#### Wavelet transform")
    st.latex(r" I(x,y) \\xrightarrow{\\text{2D-DWT}} \\{LL, LH, HL, HH\\} ")
    st.write(
        "**LL** represents approximation information; **LH**, **HL**, and **HH** "
        "represent directional detail information."
    )

# ---------------- ACQUISITION ----------------
elif page == "1. Image Acquisition":
    st.subheader("Image Acquisition")
    st.write("Upload your pomegranate dataset as a ZIP archive or upload individual images.")
    uploaded_zip = st.file_uploader("Upload dataset ZIP", type=["zip"], key="dataset_zip")
    individual = st.file_uploader(
        "Or upload image files", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
        accept_multiple_files=True, key="individual_images"
    )
    if uploaded_zip is not None:
        try:
            loaded = read_images_from_zip(uploaded_zip)
            st.session_state.images = loaded
            st.session_state.selected_image = 0
            st.success(f"Loaded {len(loaded)} images from the ZIP archive.")
        except Exception as e:
            st.error(f"Could not read ZIP archive: {e}")
    if individual:
        loaded = []
        for f in individual:
            try:
                loaded.append((f.name, Image.open(f).convert("RGB")))
            except Exception:
                pass
        st.session_state.images = loaded
        st.session_state.selected_image = 0
        st.success(f"Loaded {len(loaded)} image(s).")

    if st.session_state.images:
        names = [x[0] for x in st.session_state.images]
        idx = st.selectbox(
            "Choose an image",
            range(len(names)),
            format_func=lambda i: names[i],
            index=min(st.session_state.selected_image, len(names)-1)
        )
        st.session_state.selected_image = idx
        name, image = st.session_state.images[idx]
        rgb = pil_to_rgb(image)
        a, b = st.columns(2)
        with a:
            st.image(image, caption=f"Original image: {name}", use_container_width=True)
        with b:
            st.write("**Image information**")
            st.write(f"Filename: `{name}`")
            st.write(f"Width: {image.width} pixels")
            st.write(f"Height: {image.height} pixels")
            st.write(f"Colour channels: {rgb.shape[2]}")
            st.write(f"Format: {image.format or 'Loaded image'}")
    else:
        st.info("Upload your pomegranate dataset ZIP or individual images to begin.")

# ---------------- PREPROCESSING ----------------
elif page == "2. Preprocessing":
    st.subheader("Preprocessing and Enhancement")
    if not st.session_state.images:
        st.warning("Upload images first in Image Acquisition.")
    else:
        names = [x[0] for x in st.session_state.images]
        idx = st.selectbox("Select image", range(len(names)), format_func=lambda i: names[i])
        rgb = pil_to_rgb(st.session_state.images[idx][1])
        gray = to_gray(rgb)
        method = st.selectbox(
            "Choose preprocessing operation",
            ["Resize", "Grayscale", "HSV colour space", "Histogram equalization",
             "CLAHE contrast enhancement", "Gaussian smoothing",
             "Median filtering", "Sharpening"]
        )
        if method == "Resize":
            width = st.slider("Output width", 128, 1280, min(640, rgb.shape[1]), step=32)
            height = max(1, int(rgb.shape[0] * width / rgb.shape[1]))
            result = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
            display = result
        elif method == "Grayscale":
            result = gray
            display = result
        elif method == "HSV colour space":
            result = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
            display = result
        elif method == "Histogram equalization":
            result = cv2.equalizeHist(gray)
            display = result
        elif method == "CLAHE contrast enhancement":
            clip = st.slider("Clip limit", 1.0, 5.0, 2.0, 0.5)
            result = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(gray)
            display = result
        elif method == "Gaussian smoothing":
            k = st.select_slider("Kernel size", options=[3, 5, 7, 9], value=5)
            result = cv2.GaussianBlur(rgb, (k, k), 0)
            display = result
        elif method == "Median filtering":
            k = st.select_slider("Kernel size", options=[3, 5, 7, 9], value=5)
            result = cv2.medianBlur(rgb, k)
            display = result
        else:
            amount = st.slider("Sharpening strength", 0.5, 2.5, 1.0, 0.1)
            blurred = cv2.GaussianBlur(rgb, (0, 0), 2)
            result = cv2.addWeighted(rgb, 1 + amount, blurred, -amount, 0)
            display = result
        left, right = st.columns(2)
        with left:
            st.image(rgb, caption="Original image", use_container_width=True)
        with right:
            st.image(display, caption=method, use_container_width=True)
        st.session_state.processed_image = display
        st.success(f"{method} completed.")

# ---------------- WAVELET ----------------
elif page == "3. Wavelet Analysis":
    st.subheader("2D Discrete Wavelet Transform")
    if not st.session_state.images:
        st.warning("Upload images first in Image Acquisition.")
    else:
        names = [x[0] for x in st.session_state.images]
        idx = st.selectbox("Select image", range(len(names)), format_func=lambda i: names[i])
        rgb = pil_to_rgb(st.session_state.images[idx][1])
        gray = to_gray(rgb)
        wavelet = st.selectbox("Wavelet family", ["haar", "db2", "db4", "sym4", "coif1"])
        max_level = pywt.dwtn_max_level(gray.shape, pywt.Wavelet(wavelet))
        level = st.slider("Decomposition level", 1, max(1, min(4, max_level)), 1)
        coeffs = pywt.wavedec2(gray.astype(np.float32), wavelet=wavelet, level=level)
        approximation = coeffs[0]
        detail_h, detail_v, detail_d = coeffs[-1]
        views = [
            ("Original grayscale", gray, "gray"),
            ("LL - Approximation", normalize_u8(approximation), "gray"),
            ("LH - Horizontal detail", normalize_u8(detail_h), "gray"),
            ("HL - Vertical detail", normalize_u8(detail_v), "gray"),
            ("HH - Diagonal detail", normalize_u8(detail_d), "gray")
        ]
        cols = st.columns(3)
        for i, (label, arr, cmap) in enumerate(views):
            with cols[i % 3]:
                st.pyplot(plot_image(arr, label, cmap=cmap), use_container_width=True)
        reconstructed = pywt.waverec2(coeffs, wavelet=wavelet)
        reconstructed = np.clip(reconstructed[:gray.shape[0], :gray.shape[1]], 0, 255).astype(np.uint8)
        st.markdown("#### Reconstructed image")
        st.image(reconstructed, caption="Inverse DWT reconstruction", use_container_width=True)
        st.download_button(
            "Download reconstructed image",
            data=Image.fromarray(reconstructed).convert("L").tobytes(),
            file_name="pomegranate_reconstructed.raw",
            mime="application/octet-stream"
        )
        st.caption("The detail subbands shown are from the finest decomposition level.")

# ---------------- SEGMENTATION ----------------
elif page == "4. Image Segmentation":
    st.subheader("Image Segmentation")
    if not st.session_state.images:
        st.warning("Upload images first in Image Acquisition.")
    else:
        names = [x[0] for x in st.session_state.images]
        idx = st.selectbox("Select image", range(len(names)), format_func=lambda i: names[i])
        rgb = pil_to_rgb(st.session_state.images[idx][1])
        gray = to_gray(rgb)
        method = st.selectbox("Segmentation method", ["Otsu thresholding", "Adaptive thresholding", "Canny edge detection", "Sobel edge detection"])
        if method == "Otsu thresholding":
            _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            output = mask
        elif method == "Adaptive thresholding":
            block = st.select_slider("Neighbourhood size", options=[11, 15, 21, 31, 41], value=15)
            output = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                           cv2.THRESH_BINARY, block, 2)
        elif method == "Canny edge detection":
            low = st.slider("Lower threshold", 0, 200, 50)
            high = st.slider("Upper threshold", 50, 300, 150)
            output = cv2.Canny(gray, low, high)
        else:
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            output = normalize_u8(cv2.magnitude(gx, gy))
        a, b = st.columns(2)
        with a:
            st.image(rgb, caption="Original image", use_container_width=True)
        with b:
            st.image(output, caption=method, clamp=True, use_container_width=True)
        st.download_button("Download segmentation result", data=Image.fromarray(output).tobytes(),
                           file_name="segmentation_result.png", mime="application/octet-stream")

# ---------------- FEATURES ----------------
elif page == "5. Feature Extraction":
    st.subheader("Texture and Colour Feature Extraction")
    if not st.session_state.images:
        st.warning("Upload images first in Image Acquisition.")
    else:
        names = [x[0] for x in st.session_state.images]
        idx = st.selectbox("Select image", range(len(names)), format_func=lambda i: names[i])
        rgb = pil_to_rgb(st.session_state.images[idx][1])
        gray = to_gray(rgb)
        wavelet = st.selectbox("Wavelet for feature extraction", ["haar", "db2", "db4", "sym4"])
        coeffs = pywt.wavedec2(gray.astype(np.float32), wavelet=wavelet, level=1)
        cA, (cH, cV, cD) = coeffs
        features = {
            "LL mean": float(np.mean(cA)),
            "LL standard deviation": float(np.std(cA)),
            "LH energy": float(np.mean(cH ** 2)),
            "HL energy": float(np.mean(cV ** 2)),
            "HH energy": float(np.mean(cD ** 2)),
        }
        quantized = (gray // 16).astype(np.uint8)
        glcm = graycomatrix(quantized, distances=[1], angles=[0], levels=16,
                            symmetric=True, normed=True)
        for prop in ["contrast", "homogeneity", "energy", "correlation"]:
            features[f"GLCM {prop}"] = float(graycoprops(glcm, prop)[0, 0])
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        for i, channel in enumerate(["H", "S", "V"]):
            features[f"{channel} mean"] = float(np.mean(hsv[:, :, i]))
            features[f"{channel} std"] = float(np.std(hsv[:, :, i]))
        df = pd.DataFrame({"Feature": list(features.keys()), "Value": list(features.values())})
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button("Download extracted features (CSV)", df.to_csv(index=False).encode("utf-8"),
                           file_name="pomegranate_features.csv", mime="text/csv")

# ---------------- EXPORT ----------------
elif page == "6. Results & Export":
    st.subheader("Results and Export")
    st.write("Download an uploaded source image or the most recently generated processed image.")
    if not st.session_state.images:
        st.warning("Upload images first in Image Acquisition.")
    else:
        names = [x[0] for x in st.session_state.images]
        idx = st.selectbox("Choose source image", range(len(names)), format_func=lambda i: names[i])
        name, image = st.session_state.images[idx]
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        st.download_button("Download selected original image", buf.getvalue(),
                           file_name=Path(name).stem + ".png", mime="image/png")
        if st.session_state.processed_image is not None:
            processed = np.asarray(st.session_state.processed_image)
            out = Image.fromarray(processed)
            pbuf = io.BytesIO()
            out.save(pbuf, format="PNG")
            st.download_button("Download last preprocessing output", pbuf.getvalue(),
                               file_name="processed_image.png", mime="image/png")
        st.info("This dashboard focuses on image processing and visualization. "
                "It does not include model evaluation metrics or a classification report.")
