
# Word-Based Semantics: Exploring Classic Vector Space Models

> A hands‑on educational journey through distributional semantics, structured knowledge, and their fusion — the stepping stone ideas that underpin modern language understanding.

---

## 🧭 Why This Project Exists

Before transformers, before large language models (LLMs), and before “GPT” became a household term, there was a simple yet powerful idea: **you can understand a word by the company it keeps**. This project is a from‑scratch implementation of that idea — building dense, meaningful word vectors using nothing but a raw text corpus, some linear algebra, and a structured thesaurus.  

It was created as a **learning laboratory** to:

- Demystify how words can be represented as vectors.
- See why **count‑based methods** (co‑occurrence matrices, PPMI, SVD) still hold deep lessons.
- Understand the interplay between *distributional* similarity (from data) and *structural* similarity (from expert knowledge like WordNet).
- Evaluate against human similarity judgments (WordSim‑353) and reflect on what “semantic similarity” really means.

This is not a production translation system, nor a modern NLP toolkit. It’s a **time capsule** of ideas that later evolved into word2vec, GloVe, ELMo, BERT, and beyond — an invitation to slow down and touch the foundations.

---

## 🧱 What’s Inside

The repository implements three semantic models and a rigorous evaluation pipeline, all built on classic algorithms and sparse matrices.

### 1. Corpus & Preprocessing
- **`src/preprocess.py`** — Cleans text with spaCy: tokenisation, lemmatisation, and lowercasing.  
- **`build_corpus.py`** — Downloads targeted Wikipedia articles using `wikipediaapi` for a small, controllable corpus.  
- The default corpus (`res/processed_wiki.txt`) covers animals, technology, and abstract concepts — enough to illustrate semantic relationships without the scale of Common Crawl.

### 2. Distributional Model (`src/distributional_model.py`)
- Builds a **co‑occurrence matrix** (sparse, LIL/CSR) from a sliding context window.
- Transforms raw counts into **Positive Pointwise Mutual Information (PPMI)** to highlight meaningful associations.
- Applies **Truncated SVD** (dimensionality reduction) to obtain dense, low‑dimensional word vectors.
- Supports word similarity queries via cosine distance and basic vector visualisation (2D projection).

### 3. Structural Model (`src/structural_similarity.py`)
- Leverages **WordNet** – a human‑crafted lexical database of hierarchical relations.
- Computes **Jiang–Conrath distance** using Information Content derived from taxonomy depth.
- Converts distance to a similarity score.  
- Serves as the “reasoned” counterpart to purely statistical embeddings.

### 4. Hybrid Model (`src/hybrid_model.py`)
- Combines the two worlds by **calibrating** distributional similarities with structural cues.
- For each word, estimates a calibration factor based on WordNet‑related terms, then merges scores via a harmonic mean.
- Demonstrates how different similarity signals can complement (and sometimes contradict) each other.

### 5. Evaluation (`src/evaluate.py`)
- Benchmarks all three models against the **WordSim‑353 Crowd** dataset using **Spearman rank correlation**.
- Provides a transparent look at how well machines align with human intuition, and where they fail.

---

## 🎓 An Educational Lens

This project was designed to be **read**, not just run. The code is intentionally explicit:

- No deep learning frameworks — only **NumPy, SciPy, and scikit‑learn** for the SVD.
- Sparse matrix operations are exposed so you can see the memory/speed trade‑offs.
- PPMI and similarity calculations are hand‑crafted, showing exactly how numbers become meaning.
- The WordNet integration shows that **symbolic knowledge** still has value, even in an age of neural embeddings.

Running the code yields more than evaluation numbers; it lets you **inspect** which words ended up close to *“intelligence”*, which synonyms the model missed, and how the hybrid approach can smooth over gaps.

If you’ve ever wondered what happens *before* you type `model = Word2Vec(sentences)`, this is your answer.

---

## 🌍 Where This Fits in the AI Timeline

It’s helpful to see this project as a **baseline ancestor** of today’s language models:

| Era | Approach | Example |
|-----|----------|---------|
| Count‑based embeddings (1990s–2010s) | Co‑occurrence + SVD, PMI | LSA, HAL, COALS – **this project lives here** |
| Static prediction‑based embeddings (2013) | Shallow neural nets | word2vec, GloVe, fastText |
| Contextualised embeddings (2018) | Deep LSTM/Transformers | ELMo, BERT |
| Generative LLMs (2020–now) | Decoder Transformers | GPT‑3, GPT‑4, LLAMA |

**What this project illuminates:**

- The **distributional hypothesis** (“similar words appear in similar contexts”) is the same driving force behind modern contextual models; they just build context **dynamically** for each occurrence, while we built a single static vector per word.
- SVD reduction foreshadows the *low‑rank* nature of today’s learned embeddings.
- The hybrid calibration mirrors later “retrofitting” and “counter‑fitting” algorithms that inject external knowledge into embeddings.

In short: today’s LLMs are magic, but magic has its mechanics. This repository pulls back the curtain on the first layer of that magic.

---

## 🔁 What About Translation?

You asked if you could train one model per language and then align the vectors to translate phrases. The honest answer: **not directly, and not with this code**.

- If you trained separate `DistributionalModel`s on English and French, you’d end up with two unrelated coordinate systems. Aligning them requires a bilingual seed dictionary and a mapping technique (like Mikolov’s linear alignment), which is **not implemented here**.
- Even with aligned vectors, phrase translation is much more than word‑by‑word lookup. Meaning depends on grammar, order, and idioms — things that static word vectors cannot capture. For actual translation, a dedicated sequence‑to‑sequence model (e.g., Helsinki‑NLP OPUS‑MT, NLLB) is the tool you want.

However, the **conceptual exercise** of thinking about cross‑lingual alignment is a natural extension of this project’s spirit. If you’re curious, tools like `MUSE` or `VecMap` can take word vectors and learn a mapping; you could wire them with the vectors produced here for a small‑scale exploration.

---

## 🚀 Getting Started

### Prerequisites
- Python 3.9+
- Install dependencies:
  ```bash
  pip install numpy scipy scikit-learn spacy matplotlib nltk wikipediaapi
  python -m spacy download en_core_web_sm
  python -m nltk.downloader wordnet wordnet_ic omw-1.4
  ```

### Run the Demo
1. **Prepare a small corpus** (optional — a pre‑processed sample is included):
   ```bash
   python build_corpus.py
   python src/preprocess.py
   ```
2. **Launch the main pipeline** (models + evaluation + sample queries):
   ```bash
   python main.py
   ```
   You’ll see similarity scores, benchmark correlations, and a scatter plot of select word vectors.

### Repository Structure
```
word_based_semantics/
├── main.py                      # Entry point: training & evaluation
├── build_corpus.py              # Wikipedia corpus builder
├── src/
│   ├── distributional_model.py  # PPMI + SVD word vectors
│   ├── structural_similarity.py # WordNet Jiang–Conrath similarity
│   ├── hybrid_model.py          # Calibrated combination
│   ├── evaluate.py              # WordSim‑353 benchmarking
│   └── preprocess.py            # spaCy lemmatisation
├── res/
│   ├── processed_wiki.txt       # Processed corpus
│   └── wordsim353crowd.csv      # Human similarity judgments
└── README.md
```

---

## 🧭 Reflections & Limitations

- **Vocabulary size**: Limited to a few thousand top words for memory efficiency; it won’t capture rare terms.
- **Static representations**: Each word gets one vector, ignoring polysemy (“bank” as river vs. finance).
- **English‑centric**: WordNet and the corpus are both English; cross‑lingual work is out of scope.
- **Evaluation**: WordSim‑353 is a small, curated set — it measures a narrow slice of similarity.

Yet these limitations are *instructional*. They make the subsequent innovations (contextual embeddings, large vocabularies, cross‑lingual pretraining) feel like natural, necessary evolutions rather than miracles.

---

## 🙏 Acknowledgements

This project stands on the shoulders of decades of NLP research:
- The **distributional hypothesis** (Firth, Harris)  
- **PPMI** and **SVD‑based word vectors** (Deerwester et al., 1990; Church & Hanks, 1990)  
- **WordNet** (Princeton University)  
- **Jiang–Conrath** similarity measure  
- The **WordSim‑353** datasets (Gabrilovich et al.)

---

## 📄 License

MIT — feel free to learn, modify, and teach.

---

*Built with curiosity and a desire to truly understand the alphabet of modern AI.*
