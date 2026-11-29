"""Phase 0 check: is everything the assistant needs in place? Prints one line per check.

  1. secrets   .env and config.txt exist and are git-ignored
  2. graph     Neo4j answers and holds the full Milestone 2 graph (51,113 nodes, 163,510 relationships)
  3. groq      the API key works for every compared model (text + token counts)
  4. model     the saved MS1 model loads, reproduces the MS1 probabilities and its SHAP values add up
  5. features  the pre-race feature table is there

Run from the Milestone3 folder:   .venv\\Scripts\\python scripts\\check_setup.py
"""
import os
import subprocess
import time
from pathlib import Path

M3 = Path(__file__).resolve().parents[1]
REPO = M3.parent

# models compared in the LLM layer (decision D18): three families (SDAIA, OpenAI, Alibaba), 7B to 120B.
# Only the chat models this Groq account can use (checked 2026-11-29: the Llama chat models are not offered to it).
MODELS = {
    "allam-2-7b": {},                                                                  # SDAIA ALLaM, small
    "openai/gpt-oss-20b": {"reasoning_effort": "low", "reasoning_format": "hidden"},   # OpenAI, medium
    "qwen/qwen3.8-27b": {"reasoning_format": "hidden"},                                # Alibaba Qwen, medium (preview)
    "openai/gpt-oss-120b": {"reasoning_effort": "low", "reasoning_format": "hidden"},  # OpenAI, large
}


def report(name, ok, detail):
    print(f"[{'OK ' if ok else 'FAIL'}] {name:<9} {detail}")
    return ok


def check_secrets():
    files = [f for f in (".env", "config.txt") if (M3 / f).exists()]
    ignored = [f for f in (".env", "config.txt")
               if subprocess.run(["git", "check-ignore", "-q", f], cwd=M3).returncode == 0]
    missing = sorted({".env", "config.txt"} - set(files))
    return report("secrets", not missing and len(ignored) == 2,
                  f"present: {files or 'none'} | git-ignored: {ignored}" + (f" | missing: {missing}" if missing else ""))


def check_graph():
    if not (M3 / "config.txt").exists():
        return report("graph", False, "config.txt missing (copy config.example.txt and add the Neo4j password)")
    from neo4j import GraphDatabase
    config = {}
    for line in (M3 / "config.txt").read_text(encoding="utf-8-sig").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            config[key.strip().upper()] = value.strip()
    try:
        driver = GraphDatabase.driver(config["URI"], auth=(config["USERNAME"], config["PASSWORD"]))
        session_args = {"database": config["DATABASE"]} if config.get("DATABASE") else {}
        with driver.session(**session_args) as s:
            nodes = s.run("MATCH (n) RETURN count(n) AS c").single()["c"]
            rels = s.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
        driver.close()
    except Exception as e:                                   # noqa: BLE001 - show any connection problem
        return report("graph", False, f"cannot query Neo4j: {type(e).__name__}: {e}")
    return report("graph", (nodes, rels) == (51_113, 163_510), f"{nodes:,} nodes, {rels:,} relationships")


def check_groq():
    from dotenv import load_dotenv
    load_dotenv(M3 / ".env")
    if not os.getenv("GROQ_API_KEY") or os.getenv("GROQ_API_KEY", "").startswith("your_"):
        return report("groq", False, "GROQ_API_KEY not set in Milestone3/.env")
    from groq import Groq
    from langchain_groq import ChatGroq
    available = {m.id for m in Groq().models.list().data}
    all_ok = True
    for name, extra in MODELS.items():
        if name not in available:
            all_ok &= report("groq", False, f"{name}: not offered by Groq any more")
            continue
        try:
            llm = ChatGroq(model=name, temperature=0, max_tokens=300, max_retries=2, **extra)
            start = time.time()
            msg = llm.invoke("Reply with the single word: ready")
            usage = msg.usage_metadata or {}
            all_ok &= report("groq", bool(msg.content.strip()),
                             f"{name}: '{msg.content.strip()[:20]}' | {time.time() - start:.1f}s | "
                             f"tokens in {usage.get('input_tokens')} / out {usage.get('output_tokens')}")
        except Exception as e:                               # noqa: BLE001
            all_ok &= report("groq", False, f"{name}: {type(e).__name__}: {e}")
    return all_ok


def check_model():
    path = M3 / "models" / "podium_model.joblib"
    if not path.exists():
        return report("model", False, "models/podium_model.joblib missing (run scripts/export_ms1_model.py)")
    import joblib
    import numpy as np
    import pandas as pd
    import shap
    b = joblib.load(path)
    pipe, feats = b["pipeline"], b["features"]
    worst = max(abs(float(pipe.predict_proba(pd.DataFrame([r["record"]]).astype(float)[feats])[0, 1]) - r["probability"])
                for r in b["check_rows"])
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    explainer = shap.LinearExplainer(model, shap.maskers.Independent(prep.transform(b["X_train"]), max_samples=1000))
    rows = prep.transform(pd.DataFrame([r["record"] for r in b["check_rows"]]).astype(float)[feats])
    e = explainer(rows)
    additive = np.allclose(np.ravel(e.base_values)[0] + e.values.sum(axis=1), model.decision_function(rows), atol=1e-6)
    return report("model", worst < 1e-9 and additive,
                  f"{len(feats)} features, threshold {b['threshold']:.3f}, check P = {b['check_rows'][0]['probability']:.3f}, "
                  f"max difference {worst:.1e}, SHAP adds up: {additive}, saved with scikit-learn {b['versions']['scikit-learn']}")


def check_features():
    path = M3 / "data" / "feature_table.csv"
    if not path.exists():
        return report("features", False, "data/feature_table.csv missing (run scripts/export_ms1_model.py)")
    import pandas as pd
    t = pd.read_csv(path)
    return report("features", len(t) > 0, f"{len(t):,} driver-race rows, {t['raceId'].nunique()} races, "
                                          f"seasons {t['year'].min()}-{t['year'].max()}")


if __name__ == "__main__":
    results = [check_secrets(), check_graph(), check_groq(), check_model(), check_features()]
    print(f"\n{sum(results)} of {len(results)} checks passed")
