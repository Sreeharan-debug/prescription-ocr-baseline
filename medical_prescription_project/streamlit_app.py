import streamlit as st
from custom_ocr import review
import time
from threading import Lock
import easyocr
import torch
import paddle
import pytesseract
from paddleocr import PaddleOCR
import cv2
import numpy as np
import json
import difflib
import re
import os
from concurrent.futures import ThreadPoolExecutor

# Check standard Windows paths for Tesseract binary if not on PATH
def check_tesseract():
    default_tesseract_paths = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
    ]
    for p in default_tesseract_paths:
        if os.path.exists(p):
            pytesseract.pytesseract.tesseract_cmd = p
            break
    try:
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False

TESSERACT_AVAILABLE = check_tesseract()

# -----------------------------
# LOAD MEDICINE DATABASE
# -----------------------------
with open("medicine_db.json") as f:
    medicine_db = json.load(f)

medicine_list = list(medicine_db.keys())

# -----------------------------
# INITIALISE OCR ENGINES (cached so Streamlit doesn't reload on every run)
# -----------------------------
@st.cache_resource
def load_ocr_engines(use_gpu):
    os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
    easy_reader = easyocr.Reader(['en'], gpu=use_gpu, verbose=False)
    # Paddle 3.3.1's Windows oneDNN backend fails on the OCR model's array attributes.
    paddle_reader = PaddleOCR(lang='en', device="gpu:0" if use_gpu else "cpu",
                              enable_mkldnn=False)
    return easy_reader, paddle_reader, Lock()



# -----------------------------
# MEDICINE DETECTION FUNCTION
# -----------------------------
from custom_ocr.interpret import consensus, exact_matches, summarize


def run_easyocr(img):
    """Return (tokens, boxes) from EasyOCR."""
    try:
        results = easy_reader.readtext(img)
        tokens = [text for (_, text, _) in results]
        boxes  = [(bbox, text) for (bbox, text, _) in results]
        return tokens, boxes
    except Exception as e:
        st.warning(f"EasyOCR warning: {e}")
        return [], []


def run_paddleocr(img):
    """Return (tokens, boxes) from PaddleOCR."""
    try:
        if img is None:
            return [], []
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        # The cached predictor is shared by both passes and Streamlit sessions.
        with paddle_lock:
            results = paddle_reader.predict(img)
        tokens, boxes = [], []
        for r in results:
            if isinstance(r, dict):
                texts = r.get("rec_texts", [])
                polys = r.get("rec_polys", r.get("rec_boxes", []))
                for text in texts:
                    tokens.append(text)
                for poly, text in zip(polys, texts):
                    boxes.append((poly, text))
            elif isinstance(r, list):
                for line in r:
                    if isinstance(line, list) and len(line) == 2:
                        bbox, text_tuple = line
                        text = text_tuple[0] if isinstance(text_tuple, (list, tuple)) else str(text_tuple)
                        tokens.append(text)
                        boxes.append((bbox, text))
        return tokens, boxes
    except Exception as e:
        raise RuntimeError(f"PaddleOCR failed: {e}") from e


def paddle_result(future, label):
    try:
        return future.result()
    except RuntimeError as error:
        paddle_errors.append(f"{label}: {error}")
        return [], []


def run_tesseract(img):
    """Return (tokens, []) from Tesseract."""
    if not TESSERACT_AVAILABLE:
        return [], []
    try:
        text   = pytesseract.image_to_string(img, config='--psm 6')
        tokens = [t for t in text.split() if t.strip()]
        return tokens, []
    except Exception as e:
        print(f"Warning: Tesseract OCR error: {e}")
        return [], []


def merge_tokens(token_lists):
    """
    Union merge with near-duplicate suppression.
    Keeps a token if it doesn't already have a close match in the
    accumulated set (cutoff=0.85), preserving insertion order.
    """
    seen   = []
    merged = []
    for tokens in token_lists:
        for raw in tokens:
            norm = re.sub(r'[^a-z0-9]', '', raw.lower())
            if not norm:
                continue
            if not difflib.get_close_matches(norm, seen, n=1, cutoff=0.85):
                seen.append(norm)
                merged.append(raw)
    return merged


def extract_text_ensemble(preprocessed_img, original_img, fast=False):
    """Use the original for neural OCR and the thresholded image for Tesseract."""
    with ThreadPoolExecutor(max_workers=5) as executor:
        easy = executor.submit(run_easyocr, original_img)
        paddle = executor.submit(run_paddleocr, original_img)
        tesseract = executor.submit(run_tesseract, preprocessed_img)
        if fast:
            easy_tokens_proc, easy_boxes_proc = [], []
            paddle_tokens_proc, paddle_boxes_proc = [], []
        else:
            easy_processed = executor.submit(run_easyocr, preprocessed_img)
            paddle_processed = executor.submit(run_paddleocr, preprocessed_img)
            easy_tokens_proc, easy_boxes_proc = easy_processed.result()
            paddle_tokens_proc, paddle_boxes_proc = paddle_result(paddle_processed, "Enlarged image")

        easy_tokens_orig, easy_boxes_orig = easy.result()
        paddle_tokens_orig, paddle_boxes_orig = paddle_result(paddle, "Original image")
        tesseract_tokens, _ = tesseract.result()

    merged_tokens = merge_tokens([
        easy_tokens_orig,
        easy_tokens_proc,
        paddle_tokens_orig,
        paddle_tokens_proc,
        tesseract_tokens,
    ])

    merged_text = " ".join(merged_tokens)
    all_boxes = easy_boxes_orig + paddle_boxes_orig

    per_engine = {
        "EasyOCR": easy_tokens_orig + easy_tokens_proc,
        "PaddleOCR": paddle_tokens_orig + paddle_tokens_proc,
        "Tesseract": tesseract_tokens if TESSERACT_AVAILABLE else None,
    }

    return merged_text, all_boxes, per_engine


@st.cache_resource
def custom_readers(device):
    return review.readers(device)


def custom_review(crops, gpu, engines=None):
    st.subheader("Custom handwriting recognition")
    if not crops:
        st.info("No text regions found. Upload a close crop using Single word.")
        return
    device = "cuda" if gpu else "cpu"
    started = time.perf_counter()
    try:
        with st.spinner("Reading handwriting with both custom models…"):
            rows = review.recognize(crops, custom_readers(device), device)
    except (OSError, RuntimeError, ValueError) as error:
        if not gpu:
            st.error(f"Custom recognition failed. {error}")
            return
        st.warning("Custom GPU recognition failed. Retrying on CPU.")
        return custom_review(crops, False, engines)
    elapsed = time.perf_counter() - started
    device_name = torch.cuda.get_device_name(0) if gpu else "CPU"
    st.caption(f"{device_name} · {len(rows)} {'region' if len(rows)==1 else 'regions'} · {elapsed:.2f} s")
    st.caption("Agreement compares the two custom spellings. Partial means at least 80% similarity. CTC scores measure model output probability, not clinical accuracy.")
    candidates = {}
    for region, ((crop, reference), row) in enumerate(zip(crops, rows), 1):
        wide, attention = row["Wide CRNN"], row["Attention CRNN"]
        status, score = review.agreement(wide, attention)
        readings = {"Wide CRNN": wide, "Attention CRNN": attention}
        if reference:
            for engine, tokens in (engines or {}).items():
                if any(reference in text.split() for text in tokens or []):
                    readings[engine] = reference
        # A single source token can appear in multiple engines. Count it only once.
        vote = consensus(dict(list(readings.items())[:3]), medicine_db)
        exact = exact_matches(reference, medicine_db)
        match = next(iter(exact)) if len(exact) == 1 else None
        if vote:
            match, evidence = vote
            candidates.setdefault(match, []).append({"region":region, "support":evidence})
        with st.container(border=True):
            left, right = st.columns([1, 2])
            left.image(crop, channels="BGR", width="stretch")
            right.markdown("**Suggested medicine**")
            right.subheader(match.capitalize() if match else "No clear dictionary match")
            if vote:
                right.caption("Supported by " + ", ".join(evidence))
            similarity = f" · {score:.1%} spelling similarity" if score is not None else ""
            right.write(f"{status}{similarity}")
            right.markdown("**Verification required** · Check the original handwriting.")
            evidence = []
            for index, (engine, word) in enumerate(readings.items()):
                entry = {"Engine":engine, "Reading":word}
                if match:
                    entry["Similarity to " + match.capitalize()] = (
                        f"{review.similarity(word, match):.1%}" if word != "—" else "—")
                entry["CTC score"] = f"{row['scores'][index]:.1%}" if index < 2 and word != "—" else "—"
                evidence.append(entry)
            st.dataframe(evidence, hide_index=True, width="stretch")
            if row["Spelling suggestion"] != "—":
                st.caption("Alternative spelling from training vocabulary · " + row["Spelling suggestion"])
    return candidates


# --------------------------------------------------
# STREAMLIT UI
# --------------------------------------------------
st.title("💊 AI Prescription Reader")
st.write("Upload a prescription image to extract medicine information.")

gpu_available = (torch.cuda.is_available() and paddle.is_compiled_with_cuda()
                 and paddle.device.cuda.device_count() > 0)
mode = st.radio("Scan mode", ["Original CPU", "Fast CPU", "Fast GPU"],
                index=2 if gpu_available else 1, horizontal=True)
fast = mode != "Original CPU"
use_gpu = mode == "Fast GPU" and gpu_available
if mode == "Fast GPU" and not gpu_available:
    st.warning("GPU acceleration is unavailable. Using Fast CPU for this scan.")
workflow = st.radio("Recognition", ["Compare engines", "Single word", "Existing ensemble"],
                    horizontal=True, help="Single word runs only the two custom models on a tightly cropped name.")
if workflow == "Single word":
    st.caption("Upload one tightly cropped handwritten medicine name. Both CPU modes use the same custom recognizers.")
else:
    st.caption("Three ensemble passes." if fast else "Five ensemble passes including enlarged text.")
st.info("OCR can misread medication names and doses. Verify each result against the prescription.")

uploaded_file = st.file_uploader(
    "Upload Prescription Image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    # Decode uploaded file → OpenCV image
    file_bytes = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1) if file_bytes.size else None
    if image is None:
        st.error("Unable to read this image. Try a PNG or JPEG.")
        st.stop()

    st.image(image, caption="Uploaded Prescription", channels="BGR", width="stretch")
    if workflow == "Single word":
        custom_review([(image, "")], use_gpu)
        st.stop()

    # -----------------------------
    # PREPROCESSING
    # -----------------------------
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.convertScaleAbs(gray, alpha=1.6, beta=0)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    sharp_kernel = np.array([
        [0, -1,  0],
        [-1,  5, -1],
        [0, -1,  0]
    ])
    gray = cv2.filter2D(gray, -1, sharp_kernel)

    thresh = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11, 2
    )

    morph_kernel = np.ones((2, 2), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, morph_kernel)
    if not fast:
        thresh = cv2.resize(thresh, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    # -----------------------------
    # ENSEMBLE OCR — with spinner
    # -----------------------------
    with st.spinner("Loading OCR models…"):
        try:
            easy_reader, paddle_reader, paddle_lock = load_ocr_engines(use_gpu)
        except Exception as error:
            if not use_gpu:
                raise
            st.warning(f"GPU initialization failed. Using Fast CPU. {error}")
            use_gpu = False
            easy_reader, paddle_reader, paddle_lock = load_ocr_engines(False)
    paddle_errors = []
    started = time.perf_counter()
    with st.spinner("🔍 Running ensemble OCR (EasyOCR + PaddleOCR + Tesseract)…"):
        detected_text, easy_boxes, engine_outputs = extract_text_ensemble(thresh, image, fast=fast)
    active_mode = "Fast GPU" if use_gpu else ("Fast CPU" if fast else "Original CPU")
    st.caption(f"{active_mode} · OCR took {time.perf_counter() - started:.2f} seconds")

    if paddle_errors:
        for error in paddle_errors:
            st.warning(error)
    else:
        st.success("✅ Ensemble OCR complete.")

    # -----------------------------
    # ENGINE CONTRIBUTION EXPANDER
    # (shows what each engine contributed for transparency)
    # -----------------------------
    candidates = {}
    if workflow == "Compare engines":
        candidates = custom_review(list(review.regions(image, easy_boxes)), use_gpu, engine_outputs)
    with st.expander("🔬 View per-engine raw outputs", expanded=workflow == "Compare engines"):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.caption("EasyOCR")
            st.code(" ".join(engine_outputs.get("EasyOCR", [])) or "(nothing detected)", language=None)
        with col2:
            st.caption("PaddleOCR")
            empty_message = "Prediction failed" if paddle_errors else "(nothing detected)"
            st.code(" ".join(engine_outputs["PaddleOCR"]) or empty_message, language=None)
        with col3:
            st.caption("Tesseract")
            if not TESSERACT_AVAILABLE:
                st.caption("⚠️ Not installed / not in PATH (skipped)")
            else:
                st.code(" ".join(engine_outputs.get("Tesseract") or []) or "(nothing detected)", language=None)

    # -----------------------------
    highlight_boxes = [bbox for bbox, text in easy_boxes if exact_matches(text, medicine_db)]

    image_annotated = image.copy()
    for bbox in highlight_boxes:
        points = np.asarray(bbox).reshape(-1, 2).astype(int)
        tl = tuple(points.min(axis=0))
        br = tuple(points.max(axis=0))
        cv2.rectangle(image_annotated, tl, br, (0, 255, 0), 3)

    st.image(image_annotated, caption="OCR regions with possible dictionary matches", channels="BGR", width="stretch")

    # -----------------------------
    # AGGREGATED TEXT
    # -----------------------------
    st.subheader("📄 Aggregated Extracted Text")
    st.code(detected_text, language=None)

    # -----------------------------
    st.subheader("Interpreted Prescription")
    summary = summarize(engine_outputs, medicine_db, candidates)
    if summary["suggested_medicine"]:
        st.warning(f"Suggested medicine: {summary['suggested_medicine']}. Verification required.")
    elif summary["exact_dictionary_matches"] or summary["same_crop_consensus"]:
        st.warning("Multiple dictionary matches. Check each name against the original.")
    else:
        st.warning("Medicine unclear. Insufficient evidence for a dictionary suggestion.")
    st.caption("Strength and schedule are raw OCR readings. Verify the numbers and units against the original before use.")
    st.json(summary)
