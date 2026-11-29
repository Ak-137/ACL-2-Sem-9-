"""Build the Formula 1 Knowledge Graph in Neo4j (Milestone 2).

Reads the 9 CSV files in this script's folder and the Neo4j credentials in config.txt (URI, USERNAME, PASSWORD,
optional DATABASE), then creates the nodes and relationships of the milestone schema. Every node is written with
MERGE on its unique identifier and every relationship with MERGE, so running the script again creates no duplicates.
Missing values (\\N and empty cells) are not stored: the property is left out.
"""
import csv
from datetime import date
from pathlib import Path

from neo4j import GraphDatabase

HERE = Path(__file__).resolve().parent
BATCH_SIZE = 2000
MISSING = {"\\N", ""}


# ---------------------------------------------------------------- configuration
def read_config(path):
    """Read KEY=VALUE lines into a dict; values are looked up by key, never by line number."""
    config = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if "=" in line and not line.strip().startswith("#"):
            key, value = line.split("=", 1)
            config[key.strip().upper()] = value.strip()
    return config


# ---------------------------------------------------------------- reading and typing
def as_int(value):
    return int(value)


def as_float(value):
    return float(value)


def as_date(value):
    return date.fromisoformat(value)


def as_str(value):
    return value


def read_rows(file_name, columns):
    """Read a CSV and return one property dict per row.

    `columns` maps property name -> (CSV column, type converter). Missing values are left out of the dict.
    """
    rows = []
    with open(HERE / file_name, newline="", encoding="utf-8-sig") as f:
        for record in csv.DictReader(f):
            props = {}
            for prop, (column, convert) in columns.items():
                value = record[column].strip()
                if value not in MISSING:
                    props[prop] = convert(value)
            rows.append(props)
    return rows


SCHEMA = {
    "Season": ("seasons.csv", {"year": ("year", as_int)}),
    "Circuit": ("circuits.csv", {
        "circuitId": ("circuitId", as_int), "circuitRef": ("circuitRef", as_str), "circuit_name": ("name", as_str),
        "circuit_loc": ("location", as_str), "circuit_country": ("country", as_str), "lat": ("lat", as_float),
        "lng": ("lng", as_float), "alt": ("alt", as_int)}),
    "Status": ("status.csv", {"statusId": ("statusId", as_int), "status": ("status", as_str)}),
    "Driver": ("drivers.csv", {
        "driverId": ("driverId", as_int), "driverRef": ("driverRef", as_str), "number": ("number", as_int),
        "code": ("code", as_str), "forename": ("forename", as_str), "surname": ("surname", as_str),
        "dob": ("dob", as_date), "nationality": ("nationality", as_str)}),
    "Constructor": ("constructors.csv", {
        "constructorId": ("constructorId", as_int), "constructorRef": ("constructorRef", as_str),
        "constructor_name": ("name", as_str), "constructor_nationality": ("nationality", as_str)}),
    "Race": ("races.csv", {
        "raceId": ("raceId", as_int), "year": ("year", as_int), "round": ("round", as_int), "name": ("name", as_str),
        "date": ("date", as_date), "time": ("time", as_str),
        "circuitId": ("circuitId", as_int)}),                                     # link key, not stored
    "Result": ("results.csv", {
        "resultId": ("resultId", as_int), "number": ("number", as_int), "grid": ("grid", as_int),
        "position": ("position", as_int), "positionText": ("positionText", as_str),
        "positionOrder": ("positionOrder", as_int), "points": ("points", as_float), "laps": ("laps", as_int),
        "time": ("time", as_str), "milliseconds": ("milliseconds", as_int), "fastestLap": ("fastestLap", as_int),
        "rank": ("rank", as_int), "fastestLapTime": ("fastestLapTime", as_str),
        "fastestLapSpeed": ("fastestLapSpeed", as_float),
        "raceId": ("raceId", as_int), "driverId": ("driverId", as_int),           # link keys, not stored
        "constructorId": ("constructorId", as_int), "statusId": ("statusId", as_int)}),
    "Qualifying": ("qualifying.csv", {
        "qualifyId": ("qualifyId", as_int), "number": ("number", as_int), "position": ("position", as_int),
        "q1": ("q1", as_str), "q2": ("q2", as_str), "q3": ("q3", as_str),
        "raceId": ("raceId", as_int), "driverId": ("driverId", as_int),           # link keys, not stored
        "constructorId": ("constructorId", as_int)}),
    "PitStop": ("pit_stops.csv", {
        "raceId": ("raceId", as_int), "driverId": ("driverId", as_int),           # link keys, not stored
        "stop": ("stop", as_int), "lap": ("lap", as_int), "time": ("time", as_str), "duration": ("duration", as_str),
        "milliseconds": ("milliseconds", as_int)}),
}

KEY = {"Season": "year", "Circuit": "circuitId", "Status": "statusId", "Driver": "driverId",
       "Constructor": "constructorId", "Race": "raceId", "Result": "resultId", "Qualifying": "qualifyId",
       "PitStop": "eventId"}

LINK_KEYS = {"Race": ["circuitId"], "Result": ["raceId", "driverId", "constructorId", "statusId"],
             "Qualifying": ["raceId", "driverId", "constructorId"], "PitStop": ["raceId", "driverId"]}


def prepare(label):
    """Rows for one label: {"key": id, "props": stored properties, "links": ids of the parent nodes}."""
    file_name, columns = SCHEMA[label]
    prepared = []
    for row in read_rows(file_name, columns):
        links = {k: row.pop(k) for k in LINK_KEYS.get(label, [])}
        if label == "PitStop":
            row["eventId"] = f"{links['raceId']}:{links['driverId']}:{row['stop']}"
        if label == "Race":
            links["year"] = row["year"]
        prepared.append({"key": row[KEY[label]], "props": row, "links": links})
    return prepared


# ---------------------------------------------------------------- Cypher
NODE_QUERY = "UNWIND $rows AS row MERGE (n:{label} {{{key}: row.key}}) SET n += row.props"

RELATIONSHIP_QUERIES = {
    "Race": [
        "UNWIND $rows AS row MATCH (r:Race {raceId: row.key}) MATCH (c:Circuit {circuitId: row.links.circuitId}) "
        "MERGE (r)-[:AT_CIRCUIT]->(c)",
        "UNWIND $rows AS row MATCH (r:Race {raceId: row.key}) MATCH (s:Season {year: row.links.year}) "
        "MERGE (r)-[:IN_SEASON]->(s)"],
    "Result": [
        "UNWIND $rows AS row MATCH (f:Result {resultId: row.key}) MATCH (r:Race {raceId: row.links.raceId}) "
        "MERGE (f)-[:FOR_RACE]->(r)",
        "UNWIND $rows AS row MATCH (f:Result {resultId: row.key}) MATCH (d:Driver {driverId: row.links.driverId}) "
        "MERGE (f)-[:BY_DRIVER]->(d)",
        "UNWIND $rows AS row MATCH (f:Result {resultId: row.key}) "
        "MATCH (c:Constructor {constructorId: row.links.constructorId}) MERGE (f)-[:FOR_CONSTRUCTOR]->(c)",
        "UNWIND $rows AS row MATCH (f:Result {resultId: row.key}) MATCH (s:Status {statusId: row.links.statusId}) "
        "MERGE (f)-[:HAS_STATUS]->(s)"],
    "Qualifying": [
        "UNWIND $rows AS row MATCH (f:Qualifying {qualifyId: row.key}) MATCH (r:Race {raceId: row.links.raceId}) "
        "MERGE (f)-[:FOR_RACE]->(r)",
        "UNWIND $rows AS row MATCH (f:Qualifying {qualifyId: row.key}) MATCH (d:Driver {driverId: row.links.driverId}) "
        "MERGE (f)-[:BY_DRIVER]->(d)",
        "UNWIND $rows AS row MATCH (f:Qualifying {qualifyId: row.key}) "
        "MATCH (c:Constructor {constructorId: row.links.constructorId}) MERGE (f)-[:FOR_CONSTRUCTOR]->(c)"],
    "PitStop": [
        "UNWIND $rows AS row MATCH (f:PitStop {eventId: row.key}) MATCH (r:Race {raceId: row.links.raceId}) "
        "MERGE (f)-[:FOR_RACE]->(r)",
        "UNWIND $rows AS row MATCH (f:PitStop {eventId: row.key}) MATCH (d:Driver {driverId: row.links.driverId}) "
        "MERGE (f)-[:BY_DRIVER]->(d)"],
}

# parents first, then the fact nodes that link to them
LOAD_ORDER = ["Season", "Circuit", "Status", "Driver", "Constructor", "Race", "Result", "Qualifying", "PitStop"]


def run_batches(session, query, rows):
    for start in range(0, len(rows), BATCH_SIZE):
        session.execute_write(lambda tx, batch: tx.run(query, rows=batch).consume(), rows[start:start + BATCH_SIZE])


def main():
    config = read_config(HERE / "config.txt")
    driver = GraphDatabase.driver(config["URI"], auth=(config["USERNAME"], config["PASSWORD"]))
    driver.verify_connectivity()
    session_args = {"database": config["DATABASE"]} if config.get("DATABASE") else {}

    with driver.session(**session_args) as session:
        for label in LOAD_ORDER:                                          # one uniqueness constraint per identifier
            session.run(f"CREATE CONSTRAINT {label.lower()}_{KEY[label]} IF NOT EXISTS "
                        f"FOR (n:{label}) REQUIRE n.{KEY[label]} IS UNIQUE").consume()

        for label in LOAD_ORDER:
            rows = prepare(label)
            run_batches(session, NODE_QUERY.format(label=label, key=KEY[label]), rows)
            for query in RELATIONSHIP_QUERIES.get(label, []):
                run_batches(session, query, rows)
            print(f"{label:<12} {len(rows):>6} nodes")

        nodes = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
        relationships = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
        print(f"graph: {nodes:,} nodes, {relationships:,} relationships")
    driver.close()


if __name__ == "__main__":
    main()
