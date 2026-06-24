"""
Smoke test for offline evaluation infrastructure upgrade.
Run with: python d:/SLM_PROJECT/E1/test_eval_offline.py
"""
import sys
sys.path.insert(0, 'd:/SLM_PROJECT/E1')

errors = []

def check(label, condition, detail=""):
    if condition:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label}" + (f" -- {detail}" if detail else ""))
        errors.append(label)

# ── 1. Model manager imports ──────────────────────────────────────────────────
try:
    from evaluation.model_manager import EvalModelManager, get_manager, reset_manager
    check("model_manager imports OK", True)
except Exception as e:
    check("model_manager imports OK", False, str(e))

# ── 2. Cache discovery ────────────────────────────────────────────────────────
try:
    reset_manager()
    m = EvalModelManager()
    avail = m.discover_models()
    # all-MiniLM-L6-v2 (full name) must be detected as available
    embedding_key = "sentence-transformers/all-MiniLM-L6-v2"
    check("all-MiniLM-L6-v2 detected in cache", avail.get(embedding_key, False))
    check("discovery returns dict", isinstance(avail, dict))
    print()
    print("  Model availability map:")
    for model, found in avail.items():
        mark = "v" if found else "x"
        print(f"    {mark}  {model}")
    print()
except Exception as e:
    check("cache discovery", False, str(e))

# ── 3. print_model_status (plain text path) ───────────────────────────────────
try:
    m.print_model_status(console=None)
    check("print_model_status no crash", True)
except Exception as e:
    check("print_model_status no crash", False, str(e))

# ── 4. BERTScore fallback end-to-end ─────────────────────────────────────────
try:
    score, meta = m.bert_score_f1(
        "The capital of France is Paris.",
        "Paris is the capital city of France."
    )
    check("bert_score_f1 returns float", isinstance(score, float), str(score))
    check("bert_score_f1 score in [0,1]", 0.0 <= score <= 1.0, str(score))
    check("bert_score_f1 meta has model_used", "model_used" in meta)
    check("bert_score_f1 meta has metric_type", "metric_type" in meta)
    print(f"  INFO  BERTScore: {score:.4f}  method={meta['model_used']}")
    print()
except Exception as e:
    check("bert_score_f1 end-to-end", False, str(e))

# ── 5. Faithfulness fallback end-to-end ──────────────────────────────────────
try:
    faith, f_meta = m.faithfulness_score(
        "The fine is 500 euros.",
        "Article 12: Any violation shall incur a penalty of five hundred euros."
    )
    check("faithfulness_score returns float", isinstance(faith, float), str(faith))
    check("faithfulness_score in [0,1]", 0.0 <= faith <= 1.0, str(faith))
    check("faithfulness meta has model_used", "model_used" in f_meta)
    print(f"  INFO  Faithfulness: {faith:.4f}  method={f_meta['model_used']}")
    print()
except Exception as e:
    check("faithfulness_score end-to-end", False, str(e))

# ── 6. Empty input handling ───────────────────────────────────────────────────
try:
    s, _ = m.bert_score_f1("", "something")
    check("bert_score_f1 empty pred returns None", s is None)
    s, _ = m.faithfulness_score("", "context text")
    check("faithfulness empty answer returns None", s is None)
except Exception as e:
    check("empty input handling", False, str(e))

# ── 7. compute_answer_metrics ─────────────────────────────────────────────────
try:
    from evaluation.metrics.answer_metrics import compute_answer_metrics
    result = compute_answer_metrics("Paris is the capital.", "The capital is Paris.", "factoid")
    check("compute_answer_metrics: bert_score_f1 not None", result["bert_score_f1"] is not None)
    check("compute_answer_metrics: bert_score_method present", "bert_score_method" in result)
    check("compute_answer_metrics: bert_score_method non-empty", bool(result.get("bert_score_method")))
    check("compute_answer_metrics: exact_match present", "exact_match" in result)
    print(f"  INFO  bert_score_f1={result['bert_score_f1']:.4f}  method={result['bert_score_method']}")
    print()
except Exception as e:
    check("compute_answer_metrics", False, str(e))

# ── 8. compute_reliability_metrics ───────────────────────────────────────────
try:
    from evaluation.metrics.reliability_metrics import compute_reliability_metrics
    rel = compute_reliability_metrics(
        answer="The fine is 500 euros.",
        generated_citations=[],
        raw_scores=[0.8, 0.7, 0.6],
        gold_citations=[],
        context_chunks=[
            "Article 12: penalty of five hundred euros.",
            "Article 13: applies to all parties."
        ],
    )
    check("reliability: faithfulness_score not None", rel["faithfulness_score"] is not None)
    check("reliability: faithfulness_method present", "faithfulness_method" in rel)
    check("reliability: sc not None", rel["sc"] is not None)
    check("reliability: sc_method present", "sc_method" in rel)
    check("reliability: sr not None", rel["sr"] is not None)
    check("reliability: ss not None", rel["ss"] is not None)
    check("reliability: ebcs not None", rel["ebcs"] is not None)
    if rel["ebcs"] is not None:
        check("reliability: ebcs in [0,1]", 0.0 <= rel["ebcs"] <= 1.0, str(rel["ebcs"]))
    for k, v in rel.items():
        print(f"  INFO  {k}: {v}")
    print()
except Exception as e:
    check("compute_reliability_metrics", False, str(e))

# ── 9. Environment log ────────────────────────────────────────────────────────
try:
    import tempfile, json
    from pathlib import Path
    tmp = Path(tempfile.mkdtemp())
    log_path = m.write_environment_log(tmp, "test_experiment")
    check("environment log written", log_path.exists())
    with open(log_path) as f:
        env = json.load(f)
    check("env log has experiment", "experiment" in env)
    check("env log has bertscore_model", "bertscore_model" in env)
    check("env log has faithfulness_model", "faithfulness_model" in env)
    check("env log has embedding_model", "embedding_model" in env)
    check("env log has model_availability", "model_availability" in env)
    print(f"  INFO  env log: {json.dumps(env, indent=2)[:300]}...")
    print()
except Exception as e:
    check("environment log", False, str(e))

# ── Final ─────────────────────────────────────────────────────────────────────
print()
if errors:
    print(f"FAILED: {len(errors)} check(s) failed: {errors}")
    sys.exit(1)
else:
    print("ALL CHECKS PASSED")
