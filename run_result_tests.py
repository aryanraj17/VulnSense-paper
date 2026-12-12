
import os
import json
import traceback
from datetime import datetime

from core.ast_parser import ASTParser
from core.yara_scanner import compile_rules, scan_code
from core.gnn_scanner import GNNScanner
from core.ensemble import CodeBERTScanner, EnsembleScanner

VULNERABLE_CODE = """
void f(char *s) {
    char b[16];
    strcpy(b, s);
}
"""

SAFE_CODE = """
#include <stdio.h>

int main(void) {
    int a = 10;
    int b = 20;
    int sum = a + b;
    printf("%d\\n", sum);
    return 0;
}
"""

results = {}

def record(test_id, function):
    print(f"\n{'=' * 55}")
    print(test_id)
    print('=' * 55)

    try:
        output = function()
        results[test_id] = {
            "status": "EXECUTED",
            "output": output
        }
        print(json.dumps(output, indent=2, default=str))
    except Exception as e:
        results[test_id] = {
            "status": "ERROR",
            "error": str(e),
            "traceback": traceback.format_exc()
        }
        print("ERROR:", e)

def test_ast():
    parser = ASTParser()
    features = parser.extract_features(VULNERABLE_CODE, "c")
    lines = parser.get_dangerous_lines(VULNERABLE_CODE, "c")

    return {
        "parser_loaded": parser.get_parser("c") is not None,
        "num_nodes": features["num_nodes"],
        "dangerous_calls": features["dangerous_calls"],
        "dangerous_lines": lines,
        "feature_vector_length": len(features["feature_vector"])
    }

def test_yara():
    rules = compile_rules("rules/custom")
    matches = scan_code(VULNERABLE_CODE, rules)

    return {
        "rules_compiled": rules is not None,
        "match_count": len(matches),
        "matches": matches
    }

def test_gnn():
    scanner = GNNScanner()
    prediction = scanner.predict(VULNERABLE_CODE, "c")

    return {
        "model_loaded": scanner.model is not None,
        "prediction": prediction
    }

def test_codebert():
    scanner = CodeBERTScanner()
    prediction = scanner.predict(VULNERABLE_CODE)

    return {
        "binary_model_loaded": scanner.binary_model is not None,
        "prediction": prediction
    }

def test_ensemble():
    scanner = EnsembleScanner()
    result = scanner.scan(VULNERABLE_CODE, "c")

    return {
        "final_score": result["final_score"],
        "verdict": (
            "VULNERABLE" if result["is_vulnerable"] else "SAFE"
        ),
        "cwe": result["cwe_prediction"],
        "individual_scores": result["individual_scores"],
        "yara_matches": result["yara_matches"],
        "dangerous_lines": result["dangerous_lines"]
    }

def test_safe_code():
    scanner = EnsembleScanner()
    result = scanner.scan(SAFE_CODE, "c")

    return {
        "final_score": result["final_score"],
        "verdict": (
            "VULNERABLE" if result["is_vulnerable"] else "SAFE"
        ),
        "individual_scores": result["individual_scores"],
        "yara_matches": result["yara_matches"]
    }

if __name__ == "__main__":
    os.makedirs("results/test_cases", exist_ok=True)

    record("TC-01_AST", test_ast)
    record("TC-02_YARA", test_yara)
    record("TC-03_GNN", test_gnn)
    record("TC-04_CODEBERT", test_codebert)
    record("TC-05_ENSEMBLE", test_ensemble)
    record("TC-06_SAFE_CODE", test_safe_code)

    output_path = (
        "results/test_cases/test_results_"
        + datetime.now().strftime("%Y%m%d_%H%M%S")
        + ".json"
    )

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, default=str)

    print("\nTest execution completed.")
    print("Results saved to:", output_path)
