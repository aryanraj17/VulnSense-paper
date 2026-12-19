"""
ensemble.py
-----------
Combines scores from CodeBERT, GNN, YARA, and AST into a single vulnerability
verdict. Heavy model imports and weights are loaded lazily on first scan.
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ.setdefault('TRANSFORMERS_VERBOSITY', 'error')
os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS', '1')

WEIGHTS = {
    'codebert': 0.50,
    'gnn': 0.25,
    'yara': 0.15,
    'ast': 0.10,
}

VULN_THRESHOLD = 0.50


def _timed(label: str, start: float):
    print(f"  Startup timing: {label} in {time.perf_counter() - start:.2f}s")


class CodeBERTScanner:
    def __init__(self):
        self.binary_model = None
        self.multiclass_model = None
        self.tokenizer = None
        self.label_map = None
        self.idx_to_cwe = None
        self.torch = None
        self.device = None
        self._loaded = False

    def _ensure_loaded(self):
        if not self._loaded:
            self._load_models()
            self._loaded = True

    def _load_models(self):
        binary_path = 'models/codebert/binary'
        multiclass_path = 'models/codebert/multiclass'
        map_path = 'data/processed/cwe_label_map.json'

        start = time.perf_counter()
        try:
            import torch
            from transformers.utils import logging as transformers_logging
            from transformers import RobertaForSequenceClassification, RobertaTokenizer
            transformers_logging.set_verbosity_error()
            transformers_logging.disable_progress_bar()
            self.torch = torch
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            _timed("imported torch/transformers", start)
        except Exception as e:
            print(f"  CodeBERT dependency load error: {e}")
            return

        if os.path.exists(binary_path):
            try:
                start = time.perf_counter()
                self.tokenizer = RobertaTokenizer.from_pretrained(binary_path)
                self.binary_model = RobertaForSequenceClassification.from_pretrained(binary_path)
                self.binary_model.to(self.device)
                self.binary_model.eval()
                _timed("loaded CodeBERT binary model", start)
            except Exception as e:
                print(f"  CodeBERT binary load error: {e}")
        else:
            print("  CodeBERT binary model not found - run training first")

        if os.path.exists(multiclass_path):
            try:
                start = time.perf_counter()
                self.multiclass_model = RobertaForSequenceClassification.from_pretrained(multiclass_path)
                self.multiclass_model.to(self.device)
                self.multiclass_model.eval()
                _timed("loaded CodeBERT multiclass model", start)
            except Exception as e:
                print(f"  CodeBERT multiclass load error: {e}")

        if os.path.exists(map_path):
            with open(map_path, 'r', encoding='utf-8') as f:
                self.label_map = json.load(f)
                self.idx_to_cwe = {v: k for k, v in self.label_map.items()}

    def predict(self, code: str) -> dict:
        self._ensure_loaded()
        if not self.binary_model or not self.tokenizer or not self.torch:
            return self._fallback_prediction(code)

        try:
            inputs = self.tokenizer(
                code,
                return_tensors='pt',
                max_length=512,
                truncation=True,
                padding=True,
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with self.torch.no_grad():
                binary_outputs = self.binary_model(**inputs)
                binary_probs = self.torch.softmax(binary_outputs.logits, dim=1)
                vuln_prob = float(binary_probs[0][1].cpu())

            cwe_prediction = 'Unknown'
            cwe_confidence = 0.0

            if self.multiclass_model and vuln_prob > VULN_THRESHOLD:
                with self.torch.no_grad():
                    multi_outputs = self.multiclass_model(**inputs)
                    multi_probs = self.torch.softmax(multi_outputs.logits, dim=1)
                    cwe_idx = int(self.torch.argmax(multi_probs[0]).cpu())
                    cwe_confidence = float(multi_probs[0][cwe_idx].cpu())

                if self.idx_to_cwe:
                    cwe_prediction = self.idx_to_cwe.get(cwe_idx, 'CWE-Other')

            return {
                'probability': vuln_prob,
                'is_vulnerable': vuln_prob > VULN_THRESHOLD,
                'cwe_prediction': cwe_prediction,
                'cwe_confidence': cwe_confidence,
                'source': 'codebert',
            }

        except Exception as e:
            print(f"  CodeBERT prediction error: {e}")
            return self._fallback_prediction(code)

    def _fallback_prediction(self, code: str) -> dict:
        risky = [
            'strcpy', 'strcat', 'gets', 'sprintf',
            'system', 'exec', 'malloc', 'free',
        ]
        score = min(sum(0.15 for r in risky if r in code), 0.95)

        return {
            'probability': score,
            'is_vulnerable': score > VULN_THRESHOLD,
            'cwe_prediction': 'CWE-119' if score > 0.5 else 'Safe',
            'cwe_confidence': score,
            'source': 'fallback',
        }


class EnsembleScanner:
    def __init__(self):
        print("Initializing Ensemble Scanner (lazy mode)...")
        self.codebert = None
        self.yara_rules = None
        self.yara_scan = None
        self.ast_parser = None
        self.gnn_scanner = None
        self._yara_loaded = False
        self._gnn_loaded = False
        print("Ensemble Scanner ready. Models will load on first scan.\n")

    def _get_codebert(self):
        if self.codebert is None:
            start = time.perf_counter()
            self.codebert = CodeBERTScanner()
            _timed("initialized CodeBERT lazy wrapper", start)
        return self.codebert

    def _ensure_yara(self):
        if self._yara_loaded:
            return
        self._yara_loaded = True
        try:
            start = time.perf_counter()
            from core.yara_scanner import compile_rules, scan_code
            self.yara_rules = compile_rules('rules/custom')
            self.yara_scan = scan_code
            _timed("loaded YARA rules", start)
        except Exception as e:
            self.yara_rules = None
            self.yara_scan = None
            print(f"  YARA load error: {e}")

    def _get_ast_parser(self):
        if self.ast_parser is None:
            try:
                start = time.perf_counter()
                from core.ast_parser import ASTParser
                self.ast_parser = ASTParser()
                _timed("initialized AST parser wrapper", start)
            except Exception as e:
                self.ast_parser = None
                print(f"  AST load error: {e}")
        return self.ast_parser

    def _ensure_gnn(self):
        if self._gnn_loaded:
            return
        self._gnn_loaded = True

        gnn_path = 'models/gnn/gnn_model.pt'
        if not os.path.exists(gnn_path):
            print("  GNN model not trained yet - will skip GNN score")
            return

        try:
            start = time.perf_counter()
            from core.gnn_scanner import GNNScanner
            self.gnn_scanner = GNNScanner()
            _timed("loaded GNN scanner", start)
        except Exception as e:
            self.gnn_scanner = None
            print(f"  GNN load error: {e}")

    def scan(self, code: str, lang: str = 'c') -> dict:
        scan_start = time.perf_counter()
        print(f"  Running full scan ({lang})...")
        scores = {}
        details = {}

        cb_result = self._get_codebert().predict(code)
        scores['codebert'] = cb_result['probability']
        details['codebert'] = cb_result
        print(f"  CodeBERT score   : {scores['codebert']:.3f}")

        self._ensure_yara()
        yara_matches = []
        if self.yara_rules and self.yara_scan:
            yara_matches = self.yara_scan(code, self.yara_rules)
            scores['yara'] = self._yara_to_score(yara_matches)
            details['yara'] = yara_matches
            print(f"  YARA score       : {scores['yara']:.3f} ({len(yara_matches)} matches)")
        else:
            scores['yara'] = 0.0
            details['yara'] = []

        ast_parser = self._get_ast_parser()
        if ast_parser:
            ast_features = ast_parser.extract_features(code, lang)
            scores['ast'] = self._ast_to_score(ast_features)
            details['ast'] = ast_features
            dangerous_lines = ast_parser.get_dangerous_lines(code, lang)
            print(f"  AST score        : {scores['ast']:.3f}")
        else:
            scores['ast'] = 0.0
            details['ast'] = {}
            dangerous_lines = []

        self._ensure_gnn()
        gnn_result = self.gnn_scanner.predict(code, lang) if self.gnn_scanner else {}
        if gnn_result.get('source') == 'gnn':
            scores['gnn'] = gnn_result['probability']
            details['gnn'] = gnn_result
            print(f"  GNN score        : {scores['gnn']:.3f}")
        else:
            # No real GNN score: leave it out instead of borrowing another detector's
            details['gnn'] = {'source': 'unavailable'}
            print("  GNN score        : not available, left out")

        # Weighted average over the detectors that produced a score
        final_score = (
            sum(scores[name] * WEIGHTS[name] for name in scores) /
            sum(WEIGHTS[name] for name in scores)
        )

        # Count groups, not rules: several rules can react to the same line
        yara_high = {
            m['group'] for m in yara_matches
            if m['severity'] in ('CRITICAL', 'HIGH')
        }
        yara_medium = {
            m['group'] for m in yara_matches
            if m['severity'] == 'MEDIUM'
        } - yara_high
        # Clear enough to flag a function by themselves
        yara_direct = [
            m for m in yara_matches
            if 'FormatString' in m['rule']
            or m['rule'] == 'CWE120_BufferCopy_NoBoundsCheck'
        ]

        yara_override = (
            len(yara_high) >= 2 or
            len(yara_medium) >= 3 or
            (len(yara_high) >= 1 and len(yara_medium) >= 1) or
            len(yara_direct) >= 1
        )

        is_vulnerable = final_score > VULN_THRESHOLD or yara_override
        # ------------------------------------------------------------------
        # Determine final CWE prediction
        # Priority:
        # 1. CodeBERT multiclass prediction
        # 2. YARA detected CWE
        # 3. GNN prediction
        # 4. Unknown
        # ------------------------------------------------------------------
        cwe_prediction = details['codebert'].get(
            'cwe_prediction', 'Unknown'
        )
        # Fall back to YARA if CodeBERT has no CWE
        if cwe_prediction in ('Unknown', 'CWE-Other'):
            if yara_matches:
                first_match = yara_matches[0]
                
                if isinstance(first_match, dict):
                    cwe_prediction = first_match.get('cwe',cwe_prediction)

        # Fall back to GNN if still unknown
        if cwe_prediction in ('Unknown', 'CWE-Other'):
            gnn_details = details.get('gnn', {})

            if isinstance(gnn_details, dict):
                cwe_prediction = gnn_details.get('cwe_prediction', cwe_prediction)

        #Safe override
        if not is_vulnerable:
            cwe_prediction = 'Safe'


        print(f"  Final score      : {final_score:.3f}")
        print(f"  Verdict          : {'VULNERABLE' if is_vulnerable else 'SAFE'}")
        _timed("completed full scan", scan_start)

        return {
            'final_score': round(final_score, 4),
            'is_vulnerable': is_vulnerable,
            'cwe_prediction': cwe_prediction,
            'individual_scores': scores,
            'yara_matches': yara_matches,
            'dangerous_lines': dangerous_lines,
            'details': details,
            'language': lang,
        }

    def _yara_to_score(self, matches: list) -> float:
        if not matches:
            return 0.0

        severity_scores = {
            'CRITICAL': 1.0,
            'HIGH': 0.8,
            'MEDIUM': 0.5,
            'LOW': 0.3,
        }

        scores = [severity_scores.get(m['severity'], 0.3) for m in matches]
        base = max(scores)
        bonus = min(len({m['group'] for m in matches}) * 0.05, 0.20)
        return min(base + bonus, 1.0)

    def _ast_to_score(self, features: dict) -> float:
        if not features:
            return 0.0

        score = 0.0
        n_dangerous = len(features.get('dangerous_calls', []))
        score += min(n_dangerous * 0.15, 0.60)

        cyclomatic = features.get('cyclomatic', 1)
        if cyclomatic > 10:
            score += 0.20
        elif cyclomatic > 5:
            score += 0.10

        if features.get('has_pointer') and features.get('has_malloc'):
            score += 0.10

        if features.get('has_malloc') and features.get('has_free'):
            score += 0.10

        return min(score, 1.0)


if __name__ == '__main__':
    scanner = EnsembleScanner()
    sample = """
    void vulnerable_function(char *input) {
        char buffer[64];
        strcpy(buffer, input);
    }
    """
    print(scanner.scan(sample, lang='c'))
