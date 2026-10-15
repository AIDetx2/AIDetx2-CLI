from typing import List

class OverlappingWindowChar:

    def __init__(self, block_size: int, stride: int):
        """
        :param block_size: number of characters per block
        :param stride: number of characters to slide each time
        """
        self.block_size = block_size
        self.stride = stride

    """  def split_text(self, text: str) -> List[dict]:
        blocks = []

        if len(text) < self.block_size:
            return blocks

        for i in range(0, len(text) - self.block_size + 1, self.stride):
            block_text = text[i:i + self.block_size]

            # Avoid cutting in the middle of a word — snap to nearest space
            end = i + self.block_size
            if end < len(text) and text[end] != " ":
                # Extend forward to end of word
                while end < len(text) and text[end] != " ":
                    end += 1
            
            block_text = text[i:end]

            blocks.append({
                "text": block_text,
                "start": i,
                "end": end
            })

        return blocks """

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