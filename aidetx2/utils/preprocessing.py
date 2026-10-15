import re

def clean_text(text:str)->str:
    #print("Text",text)
    text = re.sub(r"\s+", " ", text)
    return text.lower().strip()