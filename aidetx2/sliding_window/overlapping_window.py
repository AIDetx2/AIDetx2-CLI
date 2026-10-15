from typing import List

class OverlappingWindow:

    def __init__(self,block_size: int,stride: int):
        self.block_size = block_size
        self.stride = stride

    def split_text(self,text: str) -> List[dict]:
        words = text.split()

        blocks = []


        if len(words) < self.block_size:
            return [{
                "text": text,
                "start": 0,
                "end": len(text),
            }]

        for i in range(0, len(words) - self. block_size + 1, self.stride):

            block_words = words[i:i+self.block_size]

            block_text = " ".join(block_words)

            start = len(" ".join(words[:i]))

            if i > 0:
                start += 1


            end = start + len(block_text)


            blocks.append(
                {
                    "text": block_text,
                    "start": start,
                    "end": end
                }
            )

        return blocks