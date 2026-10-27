def get_window_config_words(text: str):
    word_count = len(text.split())

    if word_count < 200:
        return word_count, word_count
    elif word_count < 1000:
        return 400, 200
    elif word_count < 3000:
        return 500, 250
    else:
        return 500, 250


def get_window_config_chars(text: str):
    char_count = len(text)

    if char_count < 1200:
        return char_count, char_count
    elif char_count < 6000:
        return 2400, 1200
    elif char_count < 15000:
        return  3000, 1500
    else:
        return 3000, 1500

