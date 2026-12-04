"""Entity extraction (Phase 2): name lists built from the graph (step 2.1) and a first, exact-match extractor (step 2.2).

What it finds in a question:
  drivers       full name ("Max Verstappen") or surname ("Verstappen"); accents optional ("Raikkonen")
  constructors  team name ("Red Bull"), its ref ("red_bull" -> "red bull") or a hand-made alias ("redbull")
  circuits      circuit name, its city ("Monza") or its ref ("interlagos")
  races         a Grand Prix name + a year ("2019 German Grand Prix"), or a circuit + one year ("Monza in 2021")
  years         "in 2022" (season), "between 2014 and 2021" / "2014-2021", "before 2020", "since 2015", "after 2019"
  nationality   "Finnish", "British" ... (drivers' nationalities in the graph)

A name that matches more than one driver ("Hamilton": Duncan 1951-53, Lewis 2007-24) is first narrowed by the
question's years (only drivers who raced in them). If more than one is left, the extractor does not guess: it returns
the candidates so the assistant can ask (the brief's rule). Names become IDs here; the queries never see names (D34).

Typo matching (rapidfuzz) and the final ambiguity policy depend on decision D14.
"""
import re
import unicodedata
from collections import defaultdict

# hand-made aliases (the brief asks for compact team aliases such as "redbull" or "mercedes amg")
CONSTRUCTOR_ALIASES = {"redbull": "red_bull", "red bull racing": "red_bull", "mercedes amg": "mercedes", "merc": "mercedes",
                       "aston": "aston_martin", "alpha tauri": "alphatauri", "toro rosso": "toro_rosso",
                       "haas": "haas", "alpine": "alpine", "sauber": "sauber", "racing point": "racing_point"}
# surnames that are also ordinary words: matched only when written with a capital ("Driver", not "which driver")
ORDINARY_WORD_SURNAMES = {"driver", "may", "speed", "love", "green", "rose", "bell", "brown"}
CIRCUIT_ALIASES = {"interlagos": "interlagos", "monaco": "monaco", "spa": "spa", "cota": "americas",
                   "yas marina": "yas_marina", "albert park": "albert_park", "baku": "baku", "jeddah": "jeddah"}


def normalize(text):
    """Lower case, accents removed ("Räikkönen" -> "raikkonen"), so a name matches with or without them."""
    text = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in text if not unicodedata.combining(ch)).lower()


def load_lexicons(session):
    """Name -> candidate IDs for every entity type, read once from the graph."""
    lex = {"driver": defaultdict(set), "constructor": defaultdict(set), "circuit": defaultdict(set),
           "gp": defaultdict(set), "nationality": set()}
    lex["driver_years"] = {}
    for r in session.run("""MATCH (d:Driver)<-[:BY_DRIVER]-(:Result)-[:FOR_RACE]->(r:Race)
                            RETURN d.driverId AS id, d.forename AS f, d.surname AS s, d.nationality AS n,
                                   min(r.year) AS first, max(r.year) AS last"""):
        lex["driver"][normalize(f"{r['f']} {r['s']}")].add(r["id"])
        lex["driver"][normalize(r["s"])].add(r["id"])
        lex["driver_years"][r["id"]] = (r["first"], r["last"])
        lex["nationality"].add(r["n"])
    refs = {}
    for r in session.run("MATCH (c:Constructor) RETURN c.constructorId AS id, c.constructor_name AS n, c.constructorRef AS ref"):
        lex["constructor"][normalize(r["n"])].add(r["id"])
        lex["constructor"][normalize(r["ref"].replace("_", " "))].add(r["id"])
        refs[r["ref"]] = r["id"]
    for alias, ref in CONSTRUCTOR_ALIASES.items():
        if ref in refs:
            lex["constructor"][alias].add(refs[ref])
    crefs = {}
    for r in session.run("MATCH (c:Circuit) RETURN c.circuitId AS id, c.circuit_name AS n, c.circuit_loc AS loc, c.circuitRef AS ref"):
        for key in (r["n"], r["loc"], r["ref"].replace("_", " ")):
            lex["circuit"][normalize(key)].add(r["id"])
        crefs[r["ref"]] = r["id"]
    for alias, ref in CIRCUIT_ALIASES.items():
        if ref in crefs:
            lex["circuit"][alias].add(crefs[ref])
    lex["races"] = {}                                  # (year, normalized GP name) -> raceId; (year, circuitId) -> [raceIds]
    lex["races_at"] = defaultdict(list)
    for r in session.run("MATCH (r:Race)-[:AT_CIRCUIT]->(c:Circuit) RETURN r.raceId AS id, r.year AS y, r.name AS n, c.circuitId AS c"):
        lex["races"][(r["y"], normalize(r["n"]))] = r["id"]
        lex["gp"][normalize(r["n"])].add(r["id"])
        lex["races_at"][(r["y"], r["c"])].append(r["id"])
    return lex


YEAR = r"((?:19|20)\d\d)"


def parse_years(text):
    """Years in the question -> season, or year_from / year_to."""
    t = normalize(text)
    m = re.search(rf"\b(?:between|from)\s+{YEAR}\s+(?:and|to|-)\s+{YEAR}\b", t) or re.search(rf"\b{YEAR}\s*[-–]\s*{YEAR}\b", t)
    if m:
        return {"year_from": int(m.group(1)), "year_to": int(m.group(2))}
    for pattern, slot, shift in ((rf"\bbefore\s+{YEAR}", "year_to", -1), (rf"\b(?:until|up to)\s+{YEAR}", "year_to", 0),
                                 (rf"\b(?:since|from)\s+{YEAR}", "year_from", 0), (rf"\bafter\s+{YEAR}", "year_from", 1)):
        m = re.search(pattern, t)
        if m:
            return {slot: int(m.group(1)) + shift}
    years = sorted({int(y) for y in re.findall(rf"\b{YEAR}\b", t)})
    if len(years) == 1:
        return {"season": years[0]}
    if len(years) == 2:
        return {"year_from": years[0], "year_to": years[1]}
    return {}


def find_names(text, lexicon):
    """Longest names first, so "Max Verstappen" wins over "Verstappen"; returns [(name, ids)]."""
    t, found = normalize(text), []
    for name in sorted(lexicon, key=len, reverse=True):
        if re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", t):
            if not any(name in other for other, _ in found):           # skip a surname inside a found full name
                found.append((name, set(lexicon[name])))
    return found


def raced_in(lex, driver_id, years):
    first, last = lex["driver_years"].get(driver_id, (None, None))
    low = years.get("season", years.get("year_from"))
    high = years.get("season", years.get("year_to"))
    return first is not None and (low is None or last >= low) and (high is None or first <= high)


def extract(text, lex):
    """Returns {"entities": slot -> ID or value, "ambiguous": slot -> [candidate IDs]}."""
    years = parse_years(text)
    entities, ambiguous = dict(years), {}
    drivers = []
    for name, ids in find_names(text, lex["driver"]):
        if " " not in name and name in lex["constructor"]:      # "Williams", "McLaren": the team, not a 1960s driver
            continue
        if name in ORDINARY_WORD_SURNAMES and not re.search(rf"\b{name.capitalize()}\b", text):
            continue                                            # "which driver gained..." is not Paddy Driver
        narrowed = {i for i in ids if raced_in(lex, i, years)} or ids
        drivers.append((name, narrowed))
    # order of appearance in the question decides driver / driver2
    drivers.sort(key=lambda item: normalize(text).find(item[0]))
    for slot, (name, ids) in zip(("driver", "driver2"), drivers):
        if len(ids) == 1:
            entities[slot] = next(iter(ids))
        else:
            ambiguous[slot] = sorted(ids)
    for slot in ("constructor", "circuit"):
        found = find_names(text, lex[slot])
        if found:
            ids = found[0][1]
            if len(ids) == 1:
                entities[slot] = next(iter(ids))
            else:
                ambiguous[slot] = sorted(ids)
    without_gp = normalize(text)
    for name, _ in find_names(text, lex["gp"]):                    # "German" in "German Grand Prix" is not a nationality
        without_gp = without_gp.replace(name, " ")
    nationalities = [n for n in lex["nationality"] if re.search(rf"\b{re.escape(normalize(n))}\b", without_gp)]
    if nationalities:
        entities["nationality"] = nationalities[0]
    # a race: GP name + one year, or circuit + one year
    season = years.get("season")
    if season is not None:
        gp = [name for name, _ in find_names(text, lex["gp"])]
        if gp and (season, gp[0]) in lex["races"]:
            entities["race"] = lex["races"][(season, gp[0])]
        elif "circuit" in entities:
            races = lex["races_at"].get((season, entities["circuit"]), [])
            if len(races) == 1:
                entities["race"] = races[0]
            elif len(races) > 1:
                ambiguous["race"] = races
    return {"entities": entities, "ambiguous": ambiguous}
