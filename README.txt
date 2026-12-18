POMEGRANATE WAVELET DIP DASHBOARD

Contents
- app.py: Streamlit dashboard
- requirements.txt: Python dependencies
- dataset/: optional place to keep your original dataset ZIP
- outputs/: optional output folder

SETUP (Windows / Anaconda Prompt)

1. Open Anaconda Prompt.
2. Change to this project folder:
   cd /d "D:\Users\DELL\Downloads\Pomegranate_Wavelet_White_Dashboard"
   (Adjust the path if you extracted the project elsewhere.)

3. Create and activate an environment:
   conda create -n pomegranate-dwt python=3.11 -y
   conda activate pomegranate-dwt

4. Install dependencies:
   pip install -r requirements.txt

5. Run the dashboard:
   streamlit run app.py

6. Open the local URL shown by Streamlit, usually:
   http://localhost:8501

DATASET
Upload your original pomegranate image archive (.zip) in the
"1. Image Acquisition" page. The archive may contain class folders or
images directly. You may also upload individual image files.

PROJECT MODULES
- Project overview
- Image acquisition and image information
- Preprocessing and enhancement
- 2D discrete wavelet transform (LL, LH, HL, HH)
- Image segmentation
- Wavelet, GLCM texture and HSV colour features
- Results and export

NOTE
This version uses a white/light dashboard theme and intentionally excludes
classification evaluation metrics and performance-metric pages. It is an
image-processing dashboard project.
