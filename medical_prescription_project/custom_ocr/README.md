# Handwritten medicine word recognition

## Attention and decoder benchmark

Use [Doctor Handwriting Recognition Dataset](https://www.kaggle.com/datasets/mrdude20/doctor-handwriting-recognition-dataset) for the fourth ZIP. The attention run adds 72 compatible crops and squeeze-and-excitation gates at three convolutional stages. The data and architecture changes are confounded. The wide model retains its previous weights. Both use the same training-only spelling list during evaluation.

```powershell
python wide_train.py dataset.zip medicine.zip iam.parquet doctor.zip
python benchmark.py dataset.zip medicine.zip doctor.zip legacy.json
python recognize.py word.png --model wide --beam --suggest
```

The saved Fast GPU run in legacy.json maps grayscale hashes to reference, merged OCR text, database output, elapsed seconds and warning flag. The benchmark checks the image identities before comparison. The stopped legacy process returned status 1 after writing all 715 predictions. No prediction warnings were logged. Exact match compares lowercased merged text to the entire crop label. Candidate coverage checks whether the reference appears as a space-delimited phrase anywhere in that text. The generic database match is not a brand transcription. Timing is indicative only. The legacy run included preprocessing and some concurrent training, while the custom timings start from resized arrays. Both omit startup. No page segmentation or dosage extraction is evaluated.

Beam search keeps eight prefixes and eight nonblank candidates per step. The optional suggestion requires a unique one-edit training word and at least five input characters. Dictionary metrics assume every suggestion is accepted. The CLI always retains the source prediction. On the 715 original test crops the wide model scored 568 greedy, 570 beam and 654 with suggestions. On 60 unseen crops the attention model scored 29, 31 and 30 respectively. Both models suggested ethosoximide for a correct transcription of the dataset label methosoximide. Among remaining wide-model errors on the primary split, fexo, napa and renova accounted for four each. The first two are below the suggestion length threshold. These are results on reused benchmarks, not an independent clinical validation.

## Wider model and unseen names

Use the two Kaggle archives described below and the [IAM training shard](https://huggingface.co/datasets/priyank-m/IAM_words_text_recognition/tree/main/data) named train-00000-of-00001-bfc7b63751c36ab0.parquet. The data loader requires PyArrow.

```powershell
python wide_train.py dataset.zip medicine.zip iam.parquet
python recognize.py word.png --model wide
```

This run starts from random weights. It uses 32 × 256 grayscale crops, 32 CTC steps, a lowercase alphabet plus space and hyphen, and greedy CTC decoding. Augmentation varies slant, baseline angle, scale, vertical offset, contrast and pixel noise. After eight epochs on 45,798 general handwriting examples, the model trains for 30 epochs on 2,947 BD and 1,371 additional medicine crops. Each batch pairs equal counts from both sources, resampling the smaller source. Validation CER on BD selects the final checkpoint.

Seed 42 reserves 40 normalized names from the second test split before training. Matching ignores case, spaces and punctuation. The holdout excludes those names from both training stages and validation. The two secondary test groups contain 254 familiar and 60 unseen crops. These groups differ from the earlier 282-crop evaluation. Raw labels may contain misspellings. Neither writer independence nor separation of near-duplicates is guaranteed. The output is a transcription of one cropped word, with no dose verification or full-page detection.

## Two-dataset experiment

Use the original BD archive and [Handwritten Medicine Data](https://www.kaggle.com/datasets/kalashsh/handwritten-medicine-data) as the second ZIP. From this directory run

```powershell
python train.py dataset.zip scores.json medicine.zip
python train.py dataset.zip scores.json --control
python compare.py dataset.zip medicine.zip
python recognize.py word.png --model expanded
```

Both new runs start from random weights without teacher weighting. The expanded run mixes 1,368 additional training crops (320 names) with 2,947 primary crops for 30 epochs and finishes with 15 primary-only epochs. The control uses primary data for all 45 epochs. Epoch counts match, but the expanded model sees more optimizer steps. Selection uses only primary validation CER. The second dataset uses the cleaned train2/test2 CSVs, lowercase alphabetic words with spaces or hyphens, and a limit of 20 CTC steps including repeated-letter separators. Exact duplicates against all primary splits are excluded. Secondary test counts are exact word matches on eligible images only.

Use a tightly cropped image of one medicine name. These experimental recognizers have seen 78 names. They do not segment pages, validate prescriptions, or reliably read unfamiliar drugs, strengths or instructions. Confirm predictions against the original image.

## Predict

Run from this directory using the project's GPU Python environment, or a Python environment with PyTorch, NumPy and OpenCV.

```powershell
python recognize.py word.png --model supervised
python recognize.py word.png --model assisted
```

## Reproduce

Download [Doctor’s Handwritten Prescription BD](https://www.kaggle.com/datasets/mamun1113/doctors-handwritten-prescription-bd-dataset) by mamun1113 and retain its original ZIP structure. Training uses the MEDICINE_NAME column, lowercased. To regenerate teacher scores use the project's PaddleOCR 3.7.0 GPU environment with the PP-OCRv6_medium_rec model. The supplied scores file also allows training without Paddle.

```powershell
python teacher.py dataset.zip scores.json
python train.py dataset.zip scores.json
```

Training replaces both checkpoints and results.json in this folder. Use a copy to keep the first run. Each checkpoint contains the character alphabet, best validation epoch and PyTorch state dictionary. The teacher only reads the training split. The scores file maps grayscale pixel hashes to PaddleOCR confidence for exact matches. All unmatched words keep their human labels and baseline weight.

## Experiment

The seven convolutional layers compress 32 × 160 grayscale images to 20 time steps. Two 256-unit bidirectional LSTM layers feed a linear character classifier with a CTC blank. Decoding collapses adjacent repeats before dropping blanks. Both runs use seed 42, random initialization, additive noise, 35 epochs, batches of 32, AdamW and cosine learning-rate decay. The assisted run multiplies each matched example's CTC weight by 1 + 0.5 × teacher confidence, then normalizes weights to mean one. This is an agreement-weighting experiment. It uses neither pretrained student weights nor teacher logits.

Exact grayscale duplicates are removed in training, validation, test order, retaining 2,947 / 744 / 715 crops. Checkpoints minimize validation character error rate. Test accuracy measures exact word matches. CER is total character edits divided by total reference characters. All splits share the same 78 names. Writer independence and near-duplicate separation are unverified. A single seed cannot establish a general advantage.
