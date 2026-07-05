import subprocess
import os
import sys

if len(sys.argv) != 3:
    print("Usage: python evaluate.py <gold_path> <processed_output_path>")
    sys.exit(1)

gold_path = sys.argv[1]
processed_output_path = sys.argv[2]

print("Evaluating results...")

eval_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "conll18_ud_eval.py")
command = ["python", eval_script, gold_path, processed_output_path, "-v"]

result = subprocess.run(command, capture_output=True, text=True)

print("### EVALUATION RESULTS ###")
print(result.stdout)
if result.stderr:
    print("### ERRORS ###")
    print(result.stderr)
