import spacy
from spacy.cli import download as spacy_download

# Load English model
MODEL = "en_core_web_sm"
try:
    nlp = spacy.load(MODEL, disable=["parser", "ner"])
except OSError:
    # model not found, download it…
    spacy_download(MODEL)
    nlp = spacy.load(MODEL, disable=["parser", "ner"])


def preprocess_text(text):
    """Corrected text normalization with proper lemmatization"""
    # Remove non-UTF8 characters before processing
    text = text.encode('utf-8', 'ignore').decode('utf-8', 'ignore')

    doc = nlp(text)
    processed_tokens = []

    for token in doc:
        if token.lemma_ == '-PRON-':
            processed_tokens.append(token.text.lower())
        else:
            # Use spaCy's lemma directly without custom verb handling
            processed_tokens.append(token.lemma_.lower())

    return " ".join(processed_tokens)

# Apply to your corpus
def preprocess_corpus(input_path, output_path):
    with open(input_path,  'r', encoding='utf-8', errors='ignore') as fin, \
         open(output_path, 'w', encoding='utf-8') as fout:

        for line in fin:
            line = line.strip()
            if not line:
                continue  # skip empty lines
            processed = preprocess_text(line)
            fout.write(processed + "\n")

if __name__ == "__main__":
    preprocess_corpus("res/tiny_corpus.txt", "res/processed_corpus.txt")
    preprocess_corpus("res/wiki_corpus.txt", "res/processed_wiki.txt")
