import os
import json
import math
import time
import logging
import warnings 
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import BertTokenizer, BertModel, logging as hf_logging
from aidetx2.features.features_extractor import FeatureExtractor
from pathlib import Path    

logger = logging.getLogger(__name__)
 
# ── Silence HuggingFace loading noise ────────────────────────────────────────
hf_logging.set_verbosity_error()
warnings.filterwarnings("ignore", message=".*Token indices sequence length.*")


BASE_DIR = Path(__file__).parent.parent.parent

BINARY_LABEL_MAP = {0: "Human", 1: "AI"}
DEFAULT_MODEL_LABEL_MAP = {
    0: "deepseek",
    1: "gpt_oss",
    2: "llama",
    3: "mistral7b",
    4: "mistral_nemo",
}

#══════════════════════════════════════════════════════════════════════════════
# MODEL DEFINITIONS  (must match training scripts exactly)
# ══════════════════════════════════════════════════════════════════════════════
 
class TemperatureScaler(nn.Module):
    """
    Temperature scaling used during BERT inference.
    calibrated_logits = logits / temperature
    """
    def __init__(self, temperature: float = 1.0):
        super().__init__()
        temperature = max(float(temperature), 1e-3)
        self.temperature = nn.Parameter(
            torch.tensor([temperature], dtype=torch.float32)
        )
 
    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature.clamp(min=1e-3)
 
 
class BinaryClassifier(nn.Module):
    """
    Binary BERT classifier (Human vs AI).
    BERT → CLS(768) → Dropout(0.3) → Linear(768,256) → ReLU
         → Dropout(0.1) → Linear(256,1) → raw logit
    """
    def __init__(self, model_name: str = "bert-base-uncased", dropout: float = 0.3):
        super().__init__()
        self.bert     = BertModel.from_pretrained(model_name)
        self.dropout  = nn.Dropout(dropout)
        self.fc1      = nn.Linear(768, 256)
        self.relu     = nn.ReLU()
        self.dropout2 = nn.Dropout(0.1)
        self.fc2      = nn.Linear(256, 1)
 
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls = outputs.last_hidden_state[:, 0, :]
        x   = self.dropout(cls)
        x   = self.fc1(x)
        x   = self.relu(x)
        x   = self.dropout2(x)
        return self.fc2(x).squeeze(-1)
 
 
class MulticlassClassifier(nn.Module):
    """
    Multiclass BERT classifier (AI source attribution).
    Same architecture as BinaryClassifier but final layer outputs num_classes logits.
    """
    def __init__(self, model_name: str = "bert-base-uncased",
                 num_classes: int = 5, dropout: float = 0.3):
        super().__init__()
        self.bert     = BertModel.from_pretrained(model_name)
        self.dropout  = nn.Dropout(dropout)
        self.fc1      = nn.Linear(768, 256)
        self.relu     = nn.ReLU()
        self.dropout2 = nn.Dropout(0.1)
        self.fc2      = nn.Linear(256, num_classes)
 
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls = outputs.last_hidden_state[:, 0, :]
        x   = self.dropout(cls)
        x   = self.fc1(x)
        x   = self.relu(x)
        x   = self.dropout2(x)
        return self.fc2(x)  # raw logits [batch, num_classes]
 
 
# ══════════════════════════════════════════════════════════════════════════════
# HEAD+TAIL TOKENIZATION  (must match training scripts exactly)
# ══════════════════════════════════════════════════════════════════════════════
 
def _tokenize_head_tail(text: str, tokenizer, max_length: int, head_tokens: int) -> dict:
    """
    Apply head+tail truncation for inference on a single text.
    Structure: [CLS] <first head_tokens> [SEP] <last tail_tokens> [SEP]
    Falls back to standard truncation for short documents.
    """
    tail_tokens = max_length - 3 - head_tokens
 
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        token_ids = tokenizer.encode(
            text, add_special_tokens=False, truncation=False
        )
 
    if len(token_ids) <= head_tokens + tail_tokens:
        return tokenizer(
            text, return_tensors="pt",
            truncation=True, max_length=max_length, padding=True,
        )
 
    head   = token_ids[:head_tokens]
    tail   = token_ids[-tail_tokens:]
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    pad_id = tokenizer.pad_token_id
 
    ids     = [cls_id] + head + [sep_id] + tail + [sep_id]
    pad_len = max_length - len(ids)
    ids     = ids + [pad_id] * pad_len
    mask    = [1] * (max_length - pad_len) + [0] * pad_len
 
    return {
        "input_ids":      torch.tensor([ids],  dtype=torch.long),
        "attention_mask": torch.tensor([mask], dtype=torch.long),
    }

class ModelRegistry:

    def __init__(self,model_path: Path = None, feature_order_path: Path = None):

        #DL
        #self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device("cpu")
        logger.info(f"ModelRegistry initialised — device: {self.device}")

        # DL binary (Human vs AI)
        self._binary_model     = None
        self._binary_scaler    = None
        self._binary_tokenizer = None
        self._binary_meta      = None
 
        # DL multiclass (AI source attribution)
        self._multi_model     = None
        self._multi_scaler    = None
        self._multi_tokenizer = None
        self._multi_meta      = None
 

        #ML
        self.models = {}
        self.ml_dir = BASE_DIR / "models" / "ml"
        self.dl_dir = BASE_DIR / "models" / "dl"
        self.binary_feature_order = None
        self.model_feature_order  = None

        self.custom_model_path         = model_path
        self.custom_feature_order_path = feature_order_path

        #BINARY MODEL
        reference_models_path = self.ml_dir / "binary"/ "reference_models_binary_final.joblib"
        reference_models = joblib.load(reference_models_path)
        #print("human_bytes size", len(reference_models["human_bytes"]))
        #print("ai_bytes size", len(reference_models["ai_bytes"]))
        self.feature_extractor = FeatureExtractor(reference_models=reference_models)

        #AI MODEL DETECTION
        reference_models_ai_path = self.ml_dir / "multiclass" /"reference_models_ai.joblib"
        reference_models_ai = joblib.load(reference_models_path)
        self.feature_extractor_model = FeatureExtractor(reference_models=reference_models)
        with open(self.ml_dir / "multiclass" /"feature_order.json") as f:
            self.model_feature_order = json.load(f)
        if self.model_feature_order is None:
            with open(self.ml_dir / "model_feature_order.json") as f:
                self.model_feature_order = json.load(f)

        if reference_models_ai_path.exists():
            reference_models_ai = joblib.load(reference_models_ai_path)
            self.feature_extractor_model = FeatureExtractor(reference_models=reference_models_ai)
        else:
            self.feature_extractor_model = self.feature_extractor  # fallback

    def load_all(self):
        """Load every model. Call once at application startup."""
        self.load_ml("binary")
        self.load_ml("model")
        self.load_dl_binary()
        self.load_dl_multiclass()

    """ def _extract_model(self, text: str) -> pd.DataFrame:
        features = self.feature_extractor_model.extract(text)
        df = pd.DataFrame([features])
        if self.model_feature_order is not None:
            #print(self.model_feature_order)
            missing = set(self.model_feature_order) - set(df.columns)
            if missing:
                raise ValueError(f"Missing features for model detection: {missing}")
            df = df[self.model_feature_order]
        return df, features """
        #return df[self.model_feature_order], features

    def _extract_model(self, text: str) -> pd.DataFrame:
        features = self.feature_extractor_model.extract(text)
        df = pd.DataFrame([features])
        if self.model_feature_order is not None:
            missing = [
                feature
                for feature in self.model_feature_order
                if feature not in df.columns
            ]
            #missing = set(self.model_feature_order) - set(df.columns)
            #print(self.model_feature_order)
            #missing = set(self.model_feature_order) - set(df.columns)
            if missing:
                raise ValueError(f"Missing features for model detection: {missing}")
            df = df[self.model_feature_order]
        return df, features

    # ── Loaders ───────────────────────────────────────────────────────────────

    """ def load_ml(self, name):
        if name in self.models:
            return

        if self.custom_model_path is not None:
            self.models[name] = joblib.load(self.custom_model_path)
            with open(self.custom_feature_order_path) as f:
                feature_order = json.load(f)
            if name == "binary":
                self.binary_feature_order = feature_order
            elif name == "model":
                self.model_feature_order = feature_order
            return

        if name == "binary":
            self.models[name] = joblib.load(self.ml_dir / "binary" /"model_XGB.joblib")
            order_path = self.ml_dir / "binary" / "feature_order.json"
            if order_path.exists():
                with open(order_path) as f:
                    self.binary_feature_order = json.load(f)
        elif name == "model":
            self.models[name] = joblib.load(self.ml_dir / "multiclass" /"model_MLP.joblib")
            order_path = self.ml_dir / "multiclass" /"feature_order.json"
            if order_path.exists():
                with open(order_path) as f:
                    self.model_feature_order = json.load(f)

        else:
            raise ValueError(f"Unknown model '{name}'") """

    
    def load_ml(self, name: str) -> None:
        if name in self.models:
            return

        if name not in ("binary", "model"):
            raise ValueError(f"Unknown ML model type: {name}")

        if self.custom_model_path is not None:
            self.models[name] = joblib.load(self.custom_model_path)

            with open(self.custom_feature_order_path, "r", encoding="utf-8") as f:
                feature_order = json.load(f)

            if not isinstance(feature_order, list) or not feature_order:
                raise ValueError(
                    "The feature-order JSON must contain a non-empty list."
                )

            if name == "binary":
                self.binary_feature_order = feature_order
            else:
                self.model_feature_order = feature_order

            return

        if name == "binary":
            model_path = self.ml_dir / "binary" / "model_XGB.joblib"
            order_path = self.ml_dir / "binary" / "feature_order.json"
            self.models[name] = joblib.load(model_path)

            if order_path.exists():
                with open(order_path, "r", encoding="utf-8") as f:
                    self.binary_feature_order = json.load(f)

        elif name == "model":
            model_path = self.ml_dir / "multiclass" / "model_MLP.joblib"
            order_path = self.ml_dir / "multiclass" / "feature_order.json"
            self.models[name] = joblib.load(model_path)

            if order_path.exists():
                with open(order_path, "r", encoding="utf-8") as f:
                    self.model_feature_order = json.load(f)


    # ── DL loaders ─────────────────────────────────────────────────────────────
 
    def load_dl_binary(self, path: str | None = None):
        """
        Load the binary BERT classifier (Human vs AI).
        path: override DL_BINARY_DIR if the saved_model is elsewhere.
        """
        dl_binary_dir = self.dl_dir / "saved_model_binary_final"
        saved_dir = path or dl_binary_dir
        if not os.path.isdir(saved_dir):
            raise FileNotFoundError(
                f"Binary DL saved_model directory not found: {saved_dir}"
            )
 
        t0   = time.perf_counter()
        meta = self._load_meta(saved_dir)
 
        tokenizer = BertTokenizer.from_pretrained(saved_dir)
 
        model = BinaryClassifier(meta["model_name"], meta["dropout"])
        model.load_state_dict(
            torch.load(
                os.path.join(saved_dir, "weights.pt"),
                map_location=self.device,
            )
        )
        model.eval().to(self.device)
 
        scaler = TemperatureScaler(meta["temp_weight"]).to(self.device)
 
        self._binary_model     = model
        self._binary_scaler    = scaler
        self._binary_tokenizer = tokenizer
        self._binary_meta      = meta
 
        elapsed = time.perf_counter() - t0
        logger.info(
            f"DL binary loaded in {elapsed:.2f}s  "
            f"threshold={meta['threshold']:.4f}  "
            f"truncation={meta['truncation_strategy']}"
        )
 
    def load_dl_multiclass(self, path: str | None = None):
        """
        Load the multiclass BERT classifier (AI source attribution).
        path: override DL_MULTICLASS_DIR if the saved_model is elsewhere.
        """
        dl_multiclass_dir = self.dl_dir / "saved_model_multiclass" / "saved_model"
        saved_dir = path or dl_multiclass_dir
        if not os.path.isdir(saved_dir):
            raise FileNotFoundError(
                f"Multiclass DL saved_model directory not found: {saved_dir}"
            )
 
        t0   = time.perf_counter()
        meta = self._load_meta(saved_dir)
 
        tokenizer = BertTokenizer.from_pretrained(saved_dir)
 
        model = MulticlassClassifier(
            meta["model_name"], meta["num_classes"], meta["dropout"]
        )
        model.load_state_dict(
            torch.load(
                os.path.join(saved_dir, "weights.pt"),
                map_location=self.device,
            )
        )
        model.eval().to(self.device)
 
        scaler = TemperatureScaler(meta["temp_weight"]).to(self.device)
 
        self._multi_model     = model
        self._multi_scaler    = scaler
        self._multi_tokenizer = tokenizer
        self._multi_meta      = meta
 
        elapsed = time.perf_counter() - t0
        logger.info(
            f"DL multiclass loaded in {elapsed:.2f}s  "
            f"classes={meta['class_names']}  "
            f"truncation={meta['truncation_strategy']}"
        )

    # ── Feature extraction ────────────────────────────────────────────────────

    """ def _extract(self, text: str) -> pd.DataFrame:
        features = self.feature_extractor.extract(text)
        return pd.DataFrame([features])
    """

    """ def _extract(self, text: str) -> pd.DataFrame:
        features = self.feature_extractor.extract(text)
        df = pd.DataFrame([features])

        if self.binary_feature_order is not None:  # ← None for defaults → skipped
            missing = set(self.binary_feature_order) - set(df.columns)
            if missing:
                raise ValueError(f"Missing features for binary model: {missing}")
            df = df[self.binary_feature_order]

        return df, features """
    
    def _extract(self, text):
        features = self.feature_extractor.extract(text)
        df = pd.DataFrame([features])

        if self.binary_feature_order is not None:
            missing = [
                feature
                for feature in self.binary_feature_order
                if feature not in df.columns
            ]

            if missing:
                raise ValueError(
                    f"Custom binary model requires unavailable features: "
                    f"{missing}"
                )

            df = df[self.binary_feature_order]

        return df, features

        
        """ # Print features for comparison with TypeScript
        print("\n=== FEATURES ===")
        for col in df.columns:
            print(f"{col}: {df[col].values[0]}")
        print(f"Total features: {len(df.columns)}")
        print("================\n")
        
        return df,features """

    # ── Confidence helpers ────────────────────────────────────────────────────

    def _confidence_binary(self, model, X: pd.DataFrame) -> float:
        clf = model.named_steps["clf"]
        if hasattr(clf, "predict_proba"):
            return float(max(model.predict_proba(X)[0]))
        elif hasattr(clf, "decision_function"):
            score = model.decision_function(X)[0]
            return float(1 / (1 + np.exp(-abs(score))))
        return 0.0

    def _confidence_multiclass(self, model, X: pd.DataFrame) -> float:
        clf = model.named_steps["clf"]
        if hasattr(clf, "predict_proba"):
            return float(max(model.predict_proba(X)[0]))
        elif hasattr(clf, "decision_function"):
            scores  = model.decision_function(X)[0]
            exp_s   = np.exp(scores - np.max(scores))
            softmax = exp_s / exp_s.sum()
            return float(max(softmax))
        return 0.0
    

    def _proba_binary(self, model, X: pd.DataFrame) -> tuple[float, float]:
        clf = model.named_steps["clf"]
        if hasattr(clf, "predict_proba"):
            proba = model.predict_proba(X)[0]
            return float(proba[0]), float(proba[1])  # (prob_human, prob_ai)
        elif hasattr(clf, "decision_function"):
            score = model.decision_function(X)[0]
            prob_ai = float(1 / (1 + np.exp(-score)))
            return 1 - prob_ai, prob_ai
        return 0.0, 0.0

    # ── Core predictors ───────────────────────────────────────────────────────

    def predict_binary(self, text: str) -> dict:
        self.load_ml("binary")

        model = self.models["binary"]

        #print("Classes:", model.classes_)

        X,features = self._extract(text)

        pred = model.predict(X)[0]

        label = BINARY_LABEL_MAP.get(pred, "Unknown")

        prob_human, prob_ai = self._proba_binary(model, X)
        #print(f"Prediction: {pred} ({label})")
        #print(f"P(Human): {prob_human:.4f}  P(AI): {prob_ai:.4f}")

        confidence = self._confidence_binary(model, X)

        return {
            "label": label,
            "prob_ai":prob_ai,
            "prob_human":prob_human,
            "model_detected": None,
            "model_probability": None,
            "features": features,
        }

    def predict_model(self, text: str) -> dict:
        """Returns which AI model generated the text + confidence."""
        self.load_ml("model")
        model = self.models["model"]
        #X = self._extract(text)
        X,features = self._extract_model(text)

        pred       = model.predict(X)[0]
        label      = DEFAULT_MODEL_LABEL_MAP.get(pred, "unknown")
        confidence = self._confidence_multiclass(model, X)

        return {"label": label, "probability": confidence, "model_detected":label,"model_probability":confidence, "prob_ai":0, "prob_human":0,"features":features}

    def predict_binary_then_model(self, text: str) -> dict:
        """First checks Human/AI; if AI, identifies the source model."""
        binary_result = self.predict_binary(text)
        #print("Binary Results",binary_result)

        if binary_result["label"] == "Human":
            return {
                "label":            "Human",
                "prob_ai":binary_result["prob_ai"],
                "prob_human":binary_result["prob_human"],
                "model_detected":   None,
                "model_probability": None,
                "features":binary_result["features"]
            }

        model_result = self.predict_model(text)
        return {
            "label":             "AI",
            "prob_ai":binary_result["prob_ai"],
            "prob_human":binary_result["prob_human"],
            "model_detected":    model_result["label"],
            "model_probability": model_result["model_probability"],
            "features":binary_result["features"]
        }

    def predict_dl_binary(self, text: str) -> dict:
        """
        Run the BERT binary classifier (Human vs AI) with head+tail tokenization.
        Returns: {
            "label":       0 | 1,
            "probability": float,
            "prediction":  "Human" | "AI"
        }
        """
        if self._binary_model is None:
            raise RuntimeError(
                "DL binary model not loaded. Call load_dl_binary() first."
            )
 
        meta = self._binary_meta
        enc  = _tokenize_head_tail(
            text,
            self._binary_tokenizer,
            meta["max_length"],
            meta["head_tokens"],
        )
 
        with torch.no_grad():
            logits = self._binary_model(
                enc["input_ids"].to(self.device),
                enc["attention_mask"].to(self.device),
            )
            logits = self._binary_scaler(logits)
            prob   = torch.sigmoid(logits).item()
 
        label = int(prob > meta["threshold"])
        return {
            "label": BINARY_LABEL_MAP[label],
            "prob_ai": round(prob, 4),
            "prob_human": round(1.0 - prob, 4),
            "model_detected": None,
            "model_probability": None,
            "features": None,
        }
 
    def predict_dl_multiclass(self, text: str) -> dict:
        """
        Run the BERT multiclass classifier (AI source attribution) with head+tail.
        Returns: {
            "label":       int,
            "prediction":  str  (e.g. "DeepSeek"),
            "probability": float,
            "all_probs":   {class_name: float, ...}
        }
        """
        if self._multi_model is None:
            raise RuntimeError(
                "DL multiclass model not loaded. Call load_dl_multiclass() first."
            )
 
        meta = self._multi_meta
        enc  = _tokenize_head_tail(
            text,
            self._multi_tokenizer,
            meta["max_length"],
            meta["head_tokens"],
        )
 
        with torch.no_grad():
            logits = self._multi_model(
                enc["input_ids"].to(self.device),
                enc["attention_mask"].to(self.device),
            )
            logits = logits / self._multi_scaler.temperature.clamp(min=1e-3)
            probs  = torch.softmax(logits, dim=-1).squeeze().cpu().numpy()
 
        predicted_idx  = int(np.argmax(probs))
        predicted_name = meta["class_names"][predicted_idx]
 
        return {
            "label":       predicted_idx,
            "probability": round(float(probs[predicted_idx]), 4),
            "model_detected":  predicted_name,
            "model_probability": round(float(probs[predicted_idx]), 4),
            "all_probs":   {
                name: round(float(p), 4)
                for name, p in zip(meta["class_names"], probs)
            },
            "prob_ai":0, 
            "prob_human":0,
            "features": None
        }
        

    def predict_binary_then_model_dl(self, text: str) -> dict:
        """First checks Human/AI; if AI, identifies the source model."""
        binary_result = self.predict_dl_binary(text)
        #print("Binary Results",binary_result)

        if binary_result["label"] == "Human":
            return {
                "label":            "Human",
                "prob_ai":binary_result["prob_ai"],
                "prob_human":binary_result["prob_human"],
                "model_detected":   None,
                "model_probability": None,
                "features":binary_result["features"]
            }

        model_result = self.predict_dl_multiclass(text)
        return {
            "label":             "AI",
            "prob_ai":binary_result["prob_ai"],
            "prob_human":binary_result["prob_human"],
            "model_detected":    model_result["model_detected"],
            "model_probability": model_result["model_probability"],
            "features":binary_result["features"]
        }
        

    # ── Unified entry point ───────────────────────────────────────────────────

    def predict(self, task: str, method: str, text: str) -> dict:
        if method == "ml":
            if task == "binary":
                return self.predict_binary(text)
            elif task == "model":
                return self.predict_model(text)
            elif task == "binary/model":
                return self.predict_binary_then_model(text)
            else:
                raise ValueError(f"Unknown task: '{task}'. Expected 'binary', 'model', or 'binary/model'.")
        
        elif method == "dl":
            if task == "binary":
                return self.predict_dl_binary(text)
            elif task == "model":
                return self.predict_dl_multiclass(text)
            elif task == "binary/model":
                return self.predict_binary_then_model_dl(text)
            else:
                raise ValueError(f"Unknown task: '{task}'.")
            
        else:
            raise ValueError(f"Unknown method: '{method}'.")


    # ── Status ─────────────────────────────────────────────────────────────────
 
    def status(self) -> dict:
        return {
            "device":              str(self.device),
            "ml_models":           list(self.ml_models.keys()),
            "ml_vectorizers":      list(self.ml_vectorizers.keys()),
            "dl_binary_loaded":    self._binary_model is not None,
            "dl_binary_threshold": (
                self._binary_meta["threshold"] if self._binary_meta else None
            ),
            "dl_multi_loaded":     self._multi_model is not None,
            "dl_multi_classes":    (
                self._multi_meta["class_names"] if self._multi_meta else None
            ),
        }
 
    # ── Helpers ────────────────────────────────────────────────────────────────
 
    @staticmethod
    def _load_meta(saved_dir: str) -> dict:
        meta_path = os.path.join(saved_dir, "meta.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"meta.json not found in {saved_dir}")
        with open(meta_path) as f:
            return json.load(f)
 