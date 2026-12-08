# Handwritten prescription OCR

The Streamlit app compares a five-pass OCR baseline, faster three-pass scans and two custom CNN–BiLSTM–CTC recognizers. It displays source crops and spelling evidence for human review. It does not verify medication identity, strength or instructions.

## Changes since [the baseline](https://github.com/Sreeharan-debug/prescription-ocr-baseline/tree/818d3f084b58a713ab2079a85c9dd103c8c5875d)

| Area | Original implementation | Current implementation |
|---|---|---|
| Recognition | EasyOCR and PaddleOCR each ran twice, Tesseract once | Original CPU retains five passes. Fast CPU and Fast GPU use the original image for each neural engine and a thresholded image for Tesseract |
| Hardware | Default library device selection | Explicit CPU or CUDA selection, cached readers per device and CPU fallback on GPU initialization failure |
| Handwriting | General OCR output merged into one string | Wide and channel-attention CRNNs read individual word crops with CTC beam search |
| Segmentation | Boxes from multiple scales | Original-image coordinates, overlapping fragment suppression and whitespace splitting for name crops |
| Interpretation | First fuzzy token or brand hit at 60% | Exact dictionary evidence or same-crop consensus in Compare engines, with scores, original readings and verification required |
| Review | A single interpreted result | Separate OCR readings, candidate spellings, conflicts and raw strength and schedule strings |

The original matcher linked the fragment ACo to Pacimol. Short fuzzy fragments no longer vote. A generic fuzzy vote requires at least six alphabetic characters, a similarity of 72% and a ten-point margin over the runner-up. A suggestion needs two votes with at least one at 80% or above, or an exact dictionary match. Conflicting candidates suppress the overall suggestion. These thresholds are experimental. The custom models share training data, so agreement can reproduce a shared error. CTC sequence scores and string similarity are different quantities.

## Run from source

Tested on Windows x64 with Python 3.11. From the repository root in PowerShell, use a fresh environment. Choose one requirements file. The GPU configuration was tested on an RTX 3070 Ti with CUDA 12.6 wheels.

```powershell
cd medical_prescription_project
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-cpu.txt
python -m pip install --force-reinstall --no-deps opencv-contrib-python==4.10.0.84
python -m streamlit run streamlit_app.py
```

For NVIDIA replace requirements-cpu.txt with requirements-gpu.txt. In that isolated GPU environment, run the following before launching Streamlit to align the bundled Windows cuDNN libraries. The final OpenCV reinstall above resolves overlapping cv2 files.

```powershell
Copy-Item .\.venv\Lib\site-packages\torch\lib\cudnn*.dll .\.venv\Lib\site-packages\nvidia\cudnn\bin\ -Force
```

EasyOCR and PaddleOCR download model files on first use. Install Tesseract with English data on PATH or in its standard Windows directory to enable its column. Single word uses the supplied custom weights. Compare engines detects regions first. Existing ensemble skips custom inference. The CLI reads test.jpeg from the project directory with `python app.py` or `python app.py --fast`.

## Measured results

### Runtime improvement

Fast GPU reduced mean processing time by **99.32%** compared with the original five-pass CPU scan on three sample images.

| Comparison | Mean before | Mean after | Runtime reduction | Speedup |
|---|---:|---:|---:|---:|
| Original CPU → Fast CPU | 41.30 s | 10.62 s | 74.29% | 3.89× |
| Original CPU → Fast GPU | 41.30 s | 0.28 s | 99.32% | 147.50× |
| Fast CPU → Fast GPU | 10.62 s | 0.28 s | 97.36% | 37.93× |

Runtime reduction = (1 − after / before) × 100%. Speedup = before / after. Calculations use the displayed rounded means.

These exploratory measurements used an RTX 3070 Ti Laptop GPU and different CPU and GPU framework builds. Models were already loaded. The original-to-GPU comparison combines fewer OCR passes with GPU acceleration. Fewer passes can lose text. The measurements predate the custom comparison interface and exclude startup and custom model inference.

### Handwritten word recognition

| Method | Exact matches on 715 BD crops | Character error rate |
|---|---:|---:|
| Initial supervised custom CRNN | 552 (77.20%) | 10.01% |
| Teacher-weighted CRNN | 552 (77.20%) | 9.59% |
| Longer supervised training | 570 (79.72%) | 8.90% |
| Wide CRNN, greedy | 568 (79.44%) | 6.24% |
| Wide CRNN, beam | 570 (79.72%) | 6.20% |
| Wide CRNN, beam plus dictionary | 654 (91.47%) | 4.36% |
| Attention CRNN, beam plus dictionary | 645 (90.21%) | 4.76% |

**91.47% applies to familiar names on cropped words when all dictionary suggestions are accepted.** The app keeps suggestions separate. On 60 crops of 40 withheld names, attention beam search recognized 31 (51.67%). Accepting dictionary suggestions reduced this to 30. The models need further independent evaluation on new writers and complete pages.

The existing Fast GPU ensemble produced 25 exact merged strings on those 715 crops and contained the reference among its guesses on 191. Its merged string often includes multiple alternatives. This comparison penalizes extra text and cannot establish a full-page accuracy gain. No external OCR product or clinical system was independently benchmarked.

See [experiment methods and dataset sources](medical_prescription_project/custom_ocr/README.md), [benchmark results](medical_prescription_project/custom_ocr/benchmark.json) and [training code](medical_prescription_project/custom_ocr/wide_train.py). Only the two deployed checkpoints are included. Recreate the four earlier checkpoints before rerunning the complete benchmark. Training images and local Python environments are excluded.

## Scope

Academic and educational use. Check every reading against the original prescription with a qualified professional. Use de-identified examples for demonstrations.
