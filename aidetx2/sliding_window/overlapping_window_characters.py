from typing import List

class OverlappingWindowChar:

    def __init__(self, block_size: int, stride: int):
        self.block_size = block_size
        self.stride = stride
        
    def split_text(self, text: str) -> List[dict]:
        blocks = []

        if len(text) < self.block_size:
            return [{
                "text": text,
                "start": 0,
                "end": len(text),
            }]

        for i in range(0, len(text) - self.block_size + 1, self.stride):
            blocks.append({
                "text": text[i:i + self.block_size],
                "start": i,
                "end": i + self.block_size
            })

        return blocks