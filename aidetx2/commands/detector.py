from pathlib import Path
from aidetx2.models.model_registry import ModelRegistry
from aidetx2.sliding_window.overlapping_window import OverlappingWindow
from aidetx2.sliding_window.overlapping_window_characters import OverlappingWindowChar
from aidetx2.sliding_window.window_config import get_window_config_chars, get_window_config_words
from collections import Counter


class Detector:

    def __init__(self,task="binary",method="ml", model_path: Path = None, feature_order_path: Path = None,):

        self.registry = ModelRegistry(
            model_path=model_path,
            feature_order_path=feature_order_path
        )
        if method == "ml":
            if task == "binary":
                self.registry.load_ml("binary")
            elif task == "model":
                self.registry.load_ml("model")
            elif task == "binary/model":
                self.registry.load_ml("binary")
                self.registry.load_ml("model")

        elif method == "dl":
            if task == "binary":
                self.registry.load_dl_binary()
            elif task == "model":
                self.registry.load_dl_multiclass()
            elif task == "binary/model":
                self.registry.load_dl_binary()
                self.registry.load_dl_multiclass()
        #self.registry = registry


    def detect(self, text: str, task="binary", method="ml", window="full", block_size=None, stride=None):

        if window == "words":

            #print("Before Window Size" , block_size, "Stride", stride)
            if block_size is None and stride is None:
                block_size, stride = get_window_config_words(text)
            elif block_size is None:
                block_size, _ = get_window_config_words(text)
            elif stride is None:
                _, stride = get_window_config_words(text)
            

            #print("After ahdhhaha Window Size" , block_size, "Stride", stride)


            splitter = OverlappingWindow(block_size, stride)

            blocks = splitter.split_text(text)

            results = []
            #for block in blocks:
                #print("Block",block,"\n")

            for block in blocks:

                prediction = self.registry.predict(task, method, block["text"])
                #print("Prediction", prediction)

                results.append(
                    {
                        "start": block["start"],
                        "end": block["end"],
                        "prob_ai":           prediction["prob_ai"],
                        "prob_human":        prediction["prob_human"],
                        "label": prediction["label"],
                        "model_detected": prediction["model_detected"],
                        "model_probability":prediction["model_probability"],
                        "features": prediction["features"],
                        
                    }
                )


            return self.aggregate(results, block_size, stride)
        
        if window == "chars":
            if block_size is None and stride is None:
                block_size, stride = get_window_config_chars(text)
            elif block_size is None:
                block_size, _ = get_window_config_chars(text)
            elif stride is None:
                _, stride = get_window_config_chars(text)

            char_window = OverlappingWindowChar(block_size,stride)

            blocks = char_window.split_text(text)

            results = []
            #for block in blocks:
                #print("Block",block,"\n")

            for block in blocks:

                prediction = self.registry.predict(task, method, block["text"])

                results.append(
                    {
                        "start": block["start"],
                        "end": block["end"],
                        "prob_ai":           prediction["prob_ai"],
                        "prob_human":        prediction["prob_human"],
                        "label": prediction["label"],
                        "model_detected": prediction["model_detected"],
                        "model_probability":prediction["model_probability"],
                        "features": prediction["features"],
                    }
                )


            return self.aggregate(results,block_size,stride)
            


    def aggregate(self, results, block_size, stride):
        if not results:
            return {"label": "unknown", "prob_ai": 0.0, "prob_human": 0.0}

        avg_prob_ai    = sum(r["prob_ai"]    for r in results) / len(results)
        avg_prob_human = sum(r["prob_human"] for r in results) / len(results)

        # Model detection aggregation
        model_labels = [r["model_detected"] for r in results if r.get("model_detected")]
        if model_labels:
            most_common_model = Counter(model_labels).most_common(1)[0][0]
            avg_model = sum(
                r["model_probability"]
                for r in results
                if r.get("model_detected") == most_common_model
            ) / sum(1 for r in results if r.get("model_detected") == most_common_model)
        else:
            most_common_model = None
            avg_model         = None

        return {
            "label":             "AI" if avg_prob_ai >= 0.5 else "Human",
            "prob_ai":           avg_prob_ai,
            "prob_human":        avg_prob_human,
            "model_detected":    most_common_model,
            "model_probability": avg_model,
            "blocks":            results,
            "window_size":       block_size,
            "stride":            stride,
        }