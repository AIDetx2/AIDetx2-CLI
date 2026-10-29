from typing import List

class SequentialWindow:
    def __init__(self, model, block_size: int):
        self.model = model
        self.block_size = block_size

    def split_text(self, text: str) -> List[str]:
        words = text.split()
        blocks = []
        for i in range(0, len(words), self.block_size):
            block = words[i:i + self.block_size]
            if len(block) == self.block_size:
                blocks.append(" ".join(block))
        return blocks

    def predict(self, text: str):
        blocks = self.split_text(text)
        predictions = [self.model.predict([b])[0] for b in blocks]

        doc_label = max(set(predictions), key=predictions.count)
        return {
            "blocks": [{"text": b, "prediction": p} for b, p in zip(blocks, predictions)],
            "document_prediction": doc_label
        }