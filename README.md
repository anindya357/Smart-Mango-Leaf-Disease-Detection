# Mango Leaf Disease Detection Web App

A full-stack application for classifying mango leaf diseases from photographs. The frontend is built with React and Vite, the prediction API uses FastAPI, and inference is performed by a fine-tuned **BEiT-Base/16** image transformer.

## Supported classes

The model predicts one of eight classes:

1. Anthracnose
2. Bacterial Canker
3. Cutting Weevil
4. Die Back
5. Gall Midge
6. Healthy
7. Powdery Mildew
8. Sooty Mould

## Research and model-development architecture

The following architecture describes the complete experimental pipeline used to validate the dataset, compare convolutional and transformer models, evaluate their performance, and select the final architecture.

```mermaid
flowchart TD
    A["Mango Leaf Disease Dataset<br/>8 classes"] --> B["Data Integrity Checking<br/>File validation<br/>SHA-256 duplicate detection<br/>Exact duplicate removal"]
    B --> C["Stratified Dataset Split<br/>Train: 70% · Validation: 15% · Test: 15%<br/>Random seed: 42"]

    C --> D["CNN Pipeline"]
    C --> E["Transformer Pipeline"]

    D --> D1["MobileNetV2"]
    D --> D2["EfficientNetB0"]
    D --> D3["ResNet50"]
    D --> D4["DenseNet121"]

    E --> E1["ViT-B/16"]
    E --> E2["DeiT"]
    E --> E3["Swin-Tiny"]
    E --> E4["BEiT-Base/16"]

    D1 & D2 & D3 & D4 --> F["CNN Transfer Learning<br/>ImageNet pretrained frozen backbone<br/>Global Average Pooling<br/>Dense 512 + ReLU<br/>Batch Normalization<br/>Dropout 0.5<br/>Softmax: 8 classes"]
    E1 & E2 & E3 & E4 --> G["Transformer Transfer Learning<br/>Frozen pretrained backbone<br/>Classification head<br/>8 classes"]

    F & G --> H["Model Training<br/>Data augmentation<br/>Transfer learning<br/>Early stopping<br/>Learning-rate scheduling"]
    H --> I["Model Evaluation<br/>Accuracy · Precision · Recall<br/>Macro F1 · Weighted F1 · Loss<br/>Confusion matrix · Training time<br/>Parameter count"]

    I --> J["Statistical Validation<br/>5-fold stratified cross-validation<br/>Mean ± SD and 95% CI<br/>Friedman and Wilcoxon tests<br/>Holm correction · Bootstrap CI<br/>McNemar test"]
    I --> K["Explainable AI<br/>CNN: Grad-CAM<br/>Transformer: patch/token attribution<br/>LIME and SHAP for all models"]

    J & K --> L["Comprehensive Comparison<br/>CNN vs. Transformer<br/>Performance · Stability<br/>Statistical significance<br/>Computational efficiency<br/>Interpretability"]
    L --> M["Best Performing Architecture<br/>Final research conclusion"]
    M --> N["Selected deployment model<br/>BEiT-Base/16 classifier head"]
```

### Architecture explanation

1. **Dataset preparation:** Every image is validated before training. SHA-256 hashes identify byte-for-byte duplicates so that repeated images can be removed and cannot leak across dataset partitions.
2. **Stratified splitting:** The clean dataset is divided into 70% training, 15% validation, and 15% testing data. Stratification maintains the relative representation of all eight classes, while seed 42 makes the split reproducible.
3. **Parallel model pipelines:** Four CNN architectures and four vision-transformer architectures are evaluated. Each uses transfer learning so useful visual features from a pretrained backbone can be reused.
4. **Classifier adaptation:** The CNN pipeline adds global average pooling and a regularized dense classification block. The transformer pipeline replaces its original head with an eight-class classifier. The backbones are frozen during classifier-head training.
5. **Training controls:** Data augmentation improves generalization, early stopping limits overfitting, and learning-rate scheduling adjusts optimization as training progresses.
6. **Evaluation and validation:** Models are compared using class-sensitive metrics as well as loss, runtime, and model size. Cross-validation, confidence intervals, and statistical tests help determine whether observed differences are reliable rather than the result of one data split.
7. **Explainability:** Grad-CAM is used for CNNs, while patch/token attribution is used for transformer models. LIME and SHAP provide model-agnostic explanations for additional comparison.
8. **Final selection:** Performance, stability, efficiency, statistical significance, and interpretability are considered together. The resulting web application deploys the trained **BEiT-Base/16** classification head stored in `model/BEiT_Base_16_classifier_head.pt`.

## Web application architecture

The research pipeline produces the checkpoint; the runtime application then uses that checkpoint for new images:

```mermaid
flowchart LR
    U["User"] -->|Selects leaf image| R["React + Vite frontend"]
    R -->|multipart/form-data| API["FastAPI /api/predict"]
    API --> V["Image validation<br/>JPEG, PNG, WebP<br/>Maximum 10 MB"]
    V --> P["BEiT image processor<br/>Resize and normalize"]
    P --> M["BEiT-Base/16<br/>Trained 8-class head"]
    M --> S["Softmax probabilities<br/>Best class + top 3"]
    S -->|JSON response| R
    R --> O["Prediction and confidence display"]
```

The backend loads the predictor only when it is first needed and caches it for later requests. Inference runs outside FastAPI's asynchronous event loop, allowing the server to remain responsive while the CPU or GPU performs classification. CUDA is used automatically when it is available; otherwise, inference runs on the CPU.

## Project structure

```text
mango_disease_final_app/
├── app.py                         # FastAPI application and request validation
├── predict.py                     # Checkpoint loading and inference service
├── requirements.txt               # Python dependencies
├── test_leaf.jpg                  # Sample image for command-line inference
├── model/
│   └── BEiT_Base_16_classifier_head.pt
└── frontend/
    ├── index.html
    ├── package.json
    ├── vite.config.js             # Development proxy to FastAPI
    └── src/
        ├── App.jsx                # Upload and prediction interface
        ├── main.jsx
        └── styles.css
```

## Prerequisites

- Python 3.10 or later
- Node.js 18 or later
- npm
- Internet access on the first run if the pretrained `microsoft/beit-base-patch16-224` backbone is not already cached

## Run locally

### 1. Start the backend

From the project root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app:app --reload
```

The API runs at `http://127.0.0.1:8000`. Interactive Swagger documentation is available at `http://127.0.0.1:8000/docs`.

### 2. Start the frontend

In a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. During development, Vite proxies requests beginning with `/api` to FastAPI at `http://127.0.0.1:8000`.

## API reference

### Health check

```http
GET /api/health
```

Response:

```json
{
  "status": "ok"
}
```

### Predict a leaf image

```http
POST /api/predict
Content-Type: multipart/form-data
```

The multipart field must be named `file`. JPEG, PNG, and WebP images up to 10 MB are accepted.

Example using curl:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/api/predict" -F "file=@test_leaf.jpg"
```

Example response:

```json
{
  "class_name": "Anthracnose",
  "confidence": 0.9918,
  "top_predictions": [
    { "class_name": "Anthracnose", "confidence": 0.9918 },
    { "class_name": "Gall Midge", "confidence": 0.0046 },
    { "class_name": "Bacterial Canker", "confidence": 0.0015 }
  ]
}
```

## Command-line prediction

The included test image can be classified without starting the web application:

```powershell
python predict.py
```

## Configuration

| Variable | Purpose | Default |
| --- | --- | --- |
| `MODEL_PATH` | Path to a compatible trained checkpoint | `model/BEiT_Base_16_classifier_head.pt` |
| `CORS_ORIGINS` | Comma-separated frontend origins allowed by FastAPI | `http://localhost:5173,http://127.0.0.1:5173` |

For separate production deployments, configure the web server to route `/api` to FastAPI or update the frontend request URL for the deployed API address.

## Production build

Build the React frontend with:

```powershell
cd frontend
npm run build
```

The optimized static files are written to `frontend/dist/`. They can be hosted by a static web server while FastAPI runs separately behind an `/api` proxy.

## Notes and limitations

- The first prediction is slower because the BEiT backbone and trained classifier are loaded into memory.
- Prediction quality depends on image clarity, lighting, leaf visibility, and similarity to the training distribution.
- Confidence is a model probability, not a guarantee of diagnostic correctness.
- This application is intended as a screening aid. Consult an agricultural specialist before applying treatments.
