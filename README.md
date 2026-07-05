# Transition-Based Dependency Parser (Arc-Eager)

This repository contains a transition-based dependency parser implementing the Arc-Eager parsing algorithm. It was developed as part of the first assignment for the course Natural Language and Text Mining (LNMT) in the Bachelor's Degree in Data Science and Engineering (GCED) at the University of A Coruña (UDC).

## Authors
* Sergio Castiñeiras Sánchez
* Hugo Silvosa Cuervo

---

## Project Overview

Dependency parsing is the task of analyzing the syntactic structure of a sentence by identifying the grammatical relationships (dependencies) between words. This project implements a transition-based dependency parser, which processes sentences incrementally using a stack-based transition system and predicts parser actions using a neural classifier.

The key components of this project are:
1. **Arc-Eager Parsing Algorithm**: A shift-reduce transition system designed to build projective dependency trees.
2. **Feature Extraction**: Generates feature representations of varying complexity (first, second, and third-order) from the parser state.
3. **Multi-Layer Perceptron (MLP) Classifier**: A neural network implemented in TensorFlow/Keras that predicts the next parsing transition and its dependency relation.
4. **Postprocessor**: A correction module to resolve ill-formed syntactic trees (e.g., headless nodes or multi-root structures) generated during inference.

---

## Transition System: Arc-Eager Algorithm

The parsing state is represented as a configuration triple $(S, B, A)$, where:
* $S$ is a **Stack** containing tokens currently being processed (initialized with a dummy `ROOT` token).
* $B$ is a **Buffer** containing remaining tokens to be processed.
* $A$ is a **Set of Arcs** containing the dependency relationships $(h, l, d)$ established so far, where $h$ is the head token index, $l$ is the dependency label, and $d$ is the dependent token index.

The parser starts at configuration $([ROOT], [w_1, w_2, \dots, w_n], \emptyset)$ and applies transitions until the buffer is empty ($B = \emptyset$). The valid Arc-Eager transitions are:

1. **SHIFT**: Moves the first token from the buffer to the stack.
   * *Transition*: $(S, b|B, A) \to (S|b, B, A)$
2. **LEFT-ARC (LA)**: Creates a dependency arc from the first token in the buffer ($b$) to the top token on the stack ($s$), and pops $s$ from the stack.
   * *Preconditions*: The stack token $s$ must not be `ROOT` and must not already have a head assigned in $A$.
   * *Transition*: $(S|s, b|B, A) \to (S, b|B, A \cup \{(b, l, s)\})$
3. **RIGHT-ARC (RA)**: Creates a dependency arc from the top token on the stack ($s$) to the first token in the buffer ($b$), and pushes $b$ onto the stack.
   * *Preconditions*: The buffer token $b$ must not already have a head assigned in $A$.
   * *Transition*: $(S|s, b|B, A) \to (S|s|b, B, A \cup \{(s, l, b)\})$
4. **REDUCE**: Pops the top token $s$ from the stack.
   * *Preconditions*: The top stack token $s$ must already have an assigned head in $A$.
   * *Transition*: $(S|s, B, A) \to (S, B, A)$

---

## Feature Extraction (Feature Orders)

To classify the correct transition for any given state, features are extracted from the stack and buffer using the `state_to_feats` method. The parser supports three feature orders:

1. **1st Order (8 features)**:
   * Extracts the word forms and Universal POS (UPOS) tags of the top two stack tokens ($s_1, s_2$) and the first two buffer tokens ($b_1, b_2$).
   * Result: 4 word features and 4 UPOS features.
2. **2nd Order (20 features)**:
   * Includes all 1st Order features.
   * Appends pairwise combinations of adjacent tokens:
     * $(s_2, s_1)$
     * $(s_1, b_1)$
   * Each second-order combination is computed for both word forms and UPOS tags, and replicated 3 times to align dimensions.
   * Result: 10 word features and 10 UPOS features.
3. **3rd Order (28 features)**:
   * Includes all 2nd Order features.
   * Appends triplet combinations of adjacent tokens:
     * $(s_2, s_1, b_1)$
     * $(s_1, b_1, b_2)$
   * Each third-order combination is computed for both word forms and UPOS tags, and replicated 2 times.
   * Result: 14 word features and 14 UPOS features.

---

## Neural Network Architectures

This project compares two neural network models (Multi-Layer Perceptrons) implemented in `src/parser/model.py`:

### Model 1: Initial Architecture
* **Structure**: A simple feedforward neural network with two dense layers (128 units followed by 64 units) using ReLU activation.
* **Regularization**: None.
* **Design Goal**: A lightweight model with a small number of parameters and fast training times to validate the first-order features. However, it suffers from overfitting and performs poorly on second and third-order feature spaces.

### Model 2: Enhanced Architecture (Final)
* **Structure**: A deeper network with three dense layers (256, 128, and 64 units) using ReLU activation.
* **Regularization**: Batch Normalization and Dropout (0.4, 0.3, and 0.2) applied after each hidden layer, combined with L2 regularization (`1e-5`) on both the embedding weights and dense kernel weights.
* **Design Goal**: Captures complex feature interactions (from second and third-order combinations) and prevents overfitting. It improves UAS and LAS substantially across all orders.

---

## Project Structure

The project has been reorganized into a modular layout:

```
P1_LNMT/
├── data/                               # Clean CoNLL-U corpus files
│   ├── en_partut-ud-dev_clean.conllu   # Development set
│   ├── en_partut-ud-test_clean.conllu  # Test set (gold-standard)
│   └── en_partut-ud-train_clean.conllu # Training set
├── outputs/                            # Model predictions and outputs
│   ├── output.conllu                   # Raw model outputs on the test set
│   ├── output_postprocessed.conllu     # Post-processed valid trees
│   └── corrupted_output.conllu         # A sample corrupted file for testing
├── results/                            # Performance log files
│   ├── results_model1.txt              # Metric evaluation logs for Model 1
│   └── results_model2.txt              # Metric evaluation logs for Model 2
├── src/                                # Source directory containing run scripts
│   ├── parser/                         # Core dependency parser package
│   │   ├── __init__.py                 # Package initialization
│   │   ├── algorithm.py                # Arc-Eager parser, Transition and Sample classes
│   │   ├── conllu_reader.py            # CoNLL-U file parser and projectivity checker
│   │   ├── conllu_token.py             # CoNLL-U Token definition
│   │   ├── model.py                    # ParserMLP architecture (Model 1 & 2)
│   │   ├── postprocessor.py            # PostProcessor class to fix invalid trees
│   │   └── state.py                    # Parser state representation (Stack/Buffer/Arcs)
│   ├── main.py                         # Main pipeline runner (trains, infers, evaluates)
│   ├── evaluate.py                     # Evaluation script wrapper
│   ├── state_to_feats_prueba.py        # Feature extraction test script
│   └── conll18_ud_eval.py              # CoNLL 2018 Shared Task evaluation script
├── P1_LNMT.pdf                         # Course assignment report (Spanish)
├── requirements.txt                    # Environment dependencies
└── README.md                           # Project documentation (this file)
```

---

## Performance Results

Each model was trained 5 times per feature order, and the results were averaged. The table below displays the Unlabeled Attachment Score (UAS) and Labeled Attachment Score (LAS) along with standard deviations (SD):

| Model | Order 1 UAS ± SD | Order 1 LAS ± SD | Order 2 UAS ± SD | Order 2 LAS ± SD | Order 3 UAS ± SD | Order 3 LAS ± SD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model 1** | 66.20 ± 1.04 | 58.55 ± 1.01 | 37.97 ± 3.62 | 29.31 ± 3.20 | 39.30 ± 14.57 | 29.30 ± 12.50 |
| **Model 2** | **74.32** ± 0.85 | **67.23** ± 0.88 | 71.10 ± 4.22 | 62.64 ± 4.87 | 73.77 ± 1.73 | 65.25 ± 2.76 |

### Discussion
* **Model 1** achieves viable results on first-order features but collapses on second and third-order features due to overfitting and lack of capacity to generalize over the enlarged vocabularies.
* **Model 2** improves scores significantly. The first-order configuration achieves the highest overall accuracy (**74.32% UAS** and **67.23% LAS**). For second and third-order features, Model 2 maintains high stability, successfully utilizing the features to provide decent results, although the increased feature complexity does not surpass first-order performance on this corpus.

---

## User Manual

### Prerequisites

Install the required packages using pip:
```bash
pip install -r requirements.txt
```

### 1. Running the Parser Pipeline

The `src/main.py` script automatically runs the full pipeline: reading training/dev sets, removing non-projective trees, generating training samples via the oracle, training the model, parsing the test set, post-processing the output to ensure tree projectivity and single-root validity, and running evaluation.

Execute the script from the project root directory:
```bash
python src/main.py <order> [model_version]
```

* **`<order>`**: Required. The order of features to extract: `1`, `2`, or `3`.
* **`[model_version]`**: Optional. The MLP architecture version to use: `1` (initial simple model) or `2` (final enhanced model). Defaults to `2`.

#### Examples:
* Run the parser with first-order features and Model 2:
  ```bash
  python src/main.py 1 2
  ```
* Run the parser with third-order features and Model 1:
  ```bash
  python src/main.py 3 1
  ```

### 2. Manual Evaluation

If you have a gold-standard CoNLL-U file and a post-processed prediction output, you can run the evaluation script independently:

```bash
python src/evaluate.py <gold_file_path> <prediction_file_path>
```

#### Example:
```bash
python src/evaluate.py data/en_partut-ud-test_clean.conllu outputs/output_postprocessed.conllu
```

### 3. Testing Feature Extraction

To visualize how the transition configurations are mapped to first, second, and third-order feature representations, you can run the test script:

```bash
python src/state_to_feats_prueba.py
```
