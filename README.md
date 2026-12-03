# TextBiasLens

**Detecting racial bias in German word embeddings using analogy tasks** — code and results of my bachelor thesis (University of Augsburg, 2023).

TextBiasLens examines the racial and ethnic bias encoded in German-language word embeddings: analogy-generation tasks and established bias metrics (PCA, Direct Bias) make hidden bias in language models visible and measurable.

📄 **The full thesis (German) is included in this repo:** [`BachelorArbeit_Hengstmengel_BiasInEmbeddings.pdf`](BachelorArbeit_Hengstmengel_BiasInEmbeddings.pdf); Pitch summary: [`Handout_Pitch_BA.pdf`](Handout_Pitch_BA.pdf)

## Core: bias analysis

The heart of the project is the bias analysis pipeline:

1. **`ConceptAnalogyGeneration.py`** — generates analogy tasks ("A is to B as C is to ?") from defining sets (see `Analogies/DefiningSets/`)
2. **`BiasEvaluation.py`** — evaluates German word embeddings for bias using PCA and the Direct Bias metric
3. **`AnalyzingSurvey.py`** — generates diagrams for the analysis of the survey results (human evaluation of generated analogies)

Every script contains a parameter section at the top for configuration — see the respective file headers.

## Training pipeline (background)

As part of the thesis, an attempt was made to train custom fastText embeddings on German-language news corpora. Due to limited compute resources, these self-trained models did not yield usable results — the scripts are included here for completeness and reproducibility of the thesis approach, as documented in the thesis itself:

- **`Preprocessing.py`** — cleans the raw news corpus text files (strips line counts, outputs one sentence per line)
- **`Model.py`** — trains a fastText embedding model, with evaluation during training

## Results

The folder [`Used_Results_Thesis/`](Used_Results_Thesis) contains the generated analogies, diagrams and analysis outputs that were used in the thesis itself.

## Setup

Requirements: Python 3 with the following packages:
- SoMaJo
- Gensim
- Numpy
- scikit-learn

## Context

Bachelor thesis, B.Sc. Informatik und Multimedia, University of Augsburg, September 2023.
Topic: *Erkennung von rassistischem Bias in deutschen Word Embeddings mithilfe von Analogie-Findungsaufgaben* — situated in the fields of NLP, AI fairness and responsible machine learning.

## Results used in the thesis
The folder Used_Results_Thesis contains the generated analogies, generated diagrams and analysation output that was used in the thesis itself. 
