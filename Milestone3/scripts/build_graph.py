"""Build the Milestone 2 knowledge graph in Neo4j for Milestone 3 (the schema is unchanged).

Reuses ../Milestone2/Create_kg.py exactly as it was submitted, with two differences in where it reads from:
  * the Neo4j login comes from Milestone3/config.txt (git-ignored), so no password is ever committed;
  * the 9 CSVs come from ../data/raw (the Kaggle files already in the repo).
MERGE makes it safe to run again: no duplicate nodes or relationships.

Run from the Milestone3 folder:   .venv\\Scripts\\python scripts\\build_graph.py
"""
import importlib.util
import sys
from pathlib import Path

from neo4j import GraphDatabase

M3 = Path(__file__).resolve().parents[1]
REPO = M3.parent
EXPECTED_NODES, EXPECTED_RELATIONSHIPS = 51_113, 163_510

spec = importlib.util.spec_from_file_location("create_kg", REPO / "Milestone2" / "Create_kg.py")
kg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kg)
kg.HERE = REPO / "data" / "raw"          # read_rows() opens HERE / <file>.csv


def main():
    config_path = M3 / "config.txt"
    if not config_path.exists():
        sys.exit("Milestone3/config.txt is missing: copy config.example.txt to config.txt and put your Neo4j password in it.")
    config = kg.read_config(config_path)
    driver = GraphDatabase.driver(config["URI"], auth=(config["USERNAME"], config["PASSWORD"]))
    driver.verify_connectivity()
    session_args = {"database": config["DATABASE"]} if config.get("DATABASE") else {}

    with driver.session(**session_args) as session:
        for label in kg.LOAD_ORDER:
            session.run(f"CREATE CONSTRAINT {label.lower()}_{kg.KEY[label]} IF NOT EXISTS "
                        f"FOR (n:{label}) REQUIRE n.{kg.KEY[label]} IS UNIQUE").consume()
        for label in kg.LOAD_ORDER:
            rows = kg.prepare(label)
            kg.run_batches(session, kg.NODE_QUERY.format(label=label, key=kg.KEY[label]), rows)
            for query in kg.RELATIONSHIP_QUERIES.get(label, []):
                kg.run_batches(session, query, rows)
            print(f"{label:<12} {len(rows):>6} nodes")
        nodes = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
        relationships = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
    driver.close()

    ok = (nodes, relationships) == (EXPECTED_NODES, EXPECTED_RELATIONSHIPS)
    print(f"graph: {nodes:,} nodes, {relationships:,} relationships "
          f"({'matches' if ok else 'DOES NOT match'} the expected {EXPECTED_NODES:,} / {EXPECTED_RELATIONSHIPS:,})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
