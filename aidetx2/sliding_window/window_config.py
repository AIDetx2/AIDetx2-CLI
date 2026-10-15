def get_window_config_words(text: str):
    word_count = len(text.split())

    if word_count < 200:
        return word_count, word_count
    elif word_count < 1000:
        return 100, 50
    elif word_count < 3000:
        return 150, 75
    else:
        return 200, 100


def get_window_config_chars(text: str):
    char_count = len(text)

    if char_count < 1000:
        return char_count, char_count
    elif char_count < 5000:
        return 500, 250
    elif char_count < 15000:
        return 750, 375
    else:
        return 1000, 500

