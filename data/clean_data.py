import pandas as pd
import json
 

def get_raw_data():
    with open("./data/shakespeare.txt") as f:
        text = f.read()

    lines = pd.Series(text.split('\n'))

    is_speaker = lines.str.match(r'^[A-Za-z ]+:\s*$')
    is_blank = lines.str.strip() == ''


    clean = lines[~is_speaker & ~is_blank] 

    result = ' '.join(clean.str.strip()) # type: ignore

    return result

def create_char_dict():
    data = get_raw_data()
    d = {}
    for i, char in enumerate(sorted(set(data))):
        d[char] = i
    with open("./data/char_to_int_dict.json", "w") as f:
        json.dump(d, f, indent=4)
    reversed_d = {v:k for k, v in d.items()}
    with open("./data/int_to_char_dict.json", "w") as f:
        json.dump(reversed_d, f, indent=4)


def get_training_data():
    data = get_raw_data()



create_char_dict()

