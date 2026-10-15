from typing import List

class SequentialWindow:
    """
    Sequential (non-overlapping) sliding window for text.
    """

    def __init__(self, model, block_size: int):
        """
        :param model: trained ML model to predict block labels
        :param block_size: number of words per block
        """
        self.model = model
        self.block_size = block_size

    def split_text(self, text: str) -> List[str]:
        """
        Split text into sequential, non-overlapping blocks.
        """
        words = text.split()
        blocks = []
        for i in range(0, len(words), self.block_size):
            block = words[i:i + self.block_size]
            if len(block) == self.block_size:
                blocks.append(" ".join(block))
        return blocks

    def predict(self, text: str):
        """
        Predict labels for each block and aggregate for document.
        """
        blocks = self.split_text(text)
        predictions = [self.model.predict([b])[0] for b in blocks]

        # Simple document-level aggregation
        doc_label = max(set(predictions), key=predictions.count)
        return {
            "blocks": [{"text": b, "prediction": p} for b, p in zip(blocks, predictions)],
            "document_prediction": doc_label
        }