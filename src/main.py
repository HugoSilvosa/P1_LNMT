################################
####
#### Práctica 1 LNMT Sergio Castiñeiras y Hugo Silvosa
####
###########################################


from parser.conllu_reader import ConlluReader
from parser.algorithm import ArcEager
from parser.model import ParserMLP
from parser.postprocessor import PostProcessor
import sys
import os

# Dynamic path resolution relative to this script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

TRAIN_PATH = os.path.join(PROJECT_ROOT, "data", "en_partut-ud-train_clean.conllu")
DEV_PATH = os.path.join(PROJECT_ROOT, "data", "en_partut-ud-dev_clean.conllu")
TEST_PATH = os.path.join(PROJECT_ROOT, "data", "en_partut-ud-test_clean.conllu")

def read_file(reader, path, inference):
    trees = reader.read_conllu_file(path, inference)
    print(f"Read a total of {len(trees)} sentences from {path}")
    print (f"Printing the first sentence of the training set... trees[0] = {trees[0]}")
    for token in trees[0]:
        print (token)
    print ()
    return trees


"""
ALREADY IMPLEMENTED
Read and convert CoNLLU files into tree structures
"""
# Initialize the ConlluReader
reader = ConlluReader()
train_trees = read_file(reader, path=TRAIN_PATH, inference=False)
dev_trees = read_file(reader, path=DEV_PATH, inference=False)
test_trees = read_file(reader, path=TEST_PATH, inference=True)

"""
We remove the non-projective sentences from the training and development set,
as the Arc-Eager algorithm cannot parse non-projective sentences.

We don't remove them from test set set, because for those we only will do inference
"""
train_trees = reader.remove_non_projective_trees(train_trees)
dev_trees = reader.remove_non_projective_trees(dev_trees)

print ("Total training trees after removing non-projective sentences", len(train_trees))
print ("Total dev trees after removing non-projective sentences", len(dev_trees))

#Create and instance of the ArcEager
arc_eager = ArcEager()


# DONE: Complete the ArcEager algorithm class.
# 1. Implement the 'oracle' function and auxiliary functions to determine the correct parser actions.
#    Note: The SHIFT action is already implemented as an example.
#    Additional Note: The 'create_initial_state()', 'final_state()', and 'gold_arcs()' functions are already implemented.
# 2. Use the 'oracle' function in ArcEager to generate all training samples, creating a dataset for training the neural model.
# 3. Utilize the same 'oracle' function to generate development samples for model tuning and evaluation.
# Se generan las muestras de entrenamiento usando el oráculo.

training_samples = []
for tree in train_trees:
    samples = arc_eager.oracle(tree)
    training_samples.extend(samples)
print("Total training samples:", len(training_samples))

# Se generan las muestras de desarrollo.
dev_samples = []
for tree in dev_trees:
    samples = arc_eager.oracle(tree)
    dev_samples.extend(samples)
print("Total development samples:", len(dev_samples))


# DONE: Implement the 'state_to_feats' function in the Sample class.
# This function should convert the current parser state into a list of features for use by the neural model classifier.

# DONE: Define and implement the neural model in the 'model.py' module.
# 1. Train the model on the generated training dataset.
# 2. Evaluate the model's performance using the development dataset.
# 3. Conduct inference on the test set with the trained model.
# 4. Save the parsing results of the test set in CoNLLU format for further analysis.
# Se crea la instancia del modelo neuronal ParserMLP.




try:
    order = int(sys.argv[1])
    if order not in [1, 2, 3]:
        print(f"Invalid features order '{order}', defaulting to 1º order.")
        order = 1
except (IndexError, ValueError):
    print("No valid order provided, defaulting to 1º order.")
    order = 1

try:
    model_version = int(sys.argv[2])
    if model_version not in [1, 2]:
        print(f"Invalid model version '{model_version}', defaulting to Model 2.")
        model_version = 2
except (IndexError, ValueError):
    print("No model version provided, defaulting to Model 2.")
    model_version = 2


print(f"Extracted features will be of {order}º order")
print(f"Model version: Model {model_version}\n\n\n\n")

parser_model = ParserMLP(word_emb_dim=100, pos_emb_dim=20, hidden_dim=64, epochs=5, batch_size=64, order=order, model_version=model_version)

# Entrenamos el modelo
parser_model.train(training_samples, dev_samples)

# Evaluamos el modelo sobre el conjunto de desarrollo
parser_model.evaluate(dev_samples)

# Realizamos inferencia sobre el conjunto de test
parsed_trees = parser_model.run(test_trees)
import copy
test_trees_copy = [copy.deepcopy(sent) for sent in test_trees]
for sent, arcs in zip(test_trees_copy, parsed_trees):
    arc_dict = {}
    for arc in arcs:
        head, label, dep = arc
        arc_dict[dep] = (head, label)
    for token in sent:
        if token.id == 0:
            continue
        if token.id in arc_dict:
            token.head = arc_dict[token.id][0]
            token.dep = arc_dict[token.id][1]
        else:
            token.head = 0
            token.dep = "root"

# DONE: Utilize the 'postprocessor' module (already implemented).
# 1. Read the output saved in the CoNLLU file and address any issues with ill-formed trees.
# 2. Specify the file path: path = "<YOUR_PATH_TO_OUTPUT_FILE>"
# 3. Process the file: trees = postprocessor.postprocess(path)
# 4. Save the processed trees to a new output file.

# Se escribe la salida en un archivo CoNLL-U
output_dir = os.path.join(PROJECT_ROOT, "outputs")
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, "output.conllu")
reader.write_conllu_file(output_path, test_trees_copy)
print("Parsed trees written to", output_path)

# Se postprocesa la salida para corregir posibles errores
postproc = PostProcessor()
processed_trees = postproc.postprocess(output_path)
processed_output_path = os.path.join(output_dir, "output_postprocessed.conllu")
reader.write_conllu_file(processed_output_path, processed_trees)
print("Post-processed trees written to", processed_output_path)


# Se evalúan los resultados

import subprocess
import os

print("Evaluating results...")

gold_path = os.path.join(PROJECT_ROOT, "data", "en_partut-ud-test_clean.conllu")

eval_script = os.path.join(SCRIPT_DIR, "conll18_ud_eval.py")
comand = ["python", eval_script, gold_path, processed_output_path, "-v"]

result = subprocess.run(comand, capture_output=True, text=True)

print("### EVALUATION RESULTS ###")
print(result.stdout)
if result.stderr:
    print("### ERRORS ###")
    print(result.stderr)