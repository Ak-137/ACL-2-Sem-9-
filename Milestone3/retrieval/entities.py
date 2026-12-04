"""Entity extraction (Phase 2): name lists built from the graph (step 2.1) and the extractor (step 2.2, D14).

What it finds in a question:
  drivers       full name ("Max Verstappen") or surname ("Verstappen"); accents optional ("Raikkonen")
  constructors  team name ("Red Bull"), its ref ("red_bull" -> "red bull") or a hand-made alias ("redbull")
  circuits      circuit name, its city ("Monza") or its ref ("interlagos")
  races         a Grand Prix name + a year ("2019 German Grand Prix"), or a circuit + one year ("Monza in 2021")
  years         "in 2022" (season), "between 2014 and 2021" / "2014-2021", "before 2020", "since 2015", "after 2019"
  nationality   "Finnish", "British" ... (drivers' nationalities in the graph)

D14 (agreed 4 Dec):
  - exact names first; then a typo ("Hamiltn", "Leclrec", "Ferari") is matched with rapidfuzz on the words that are not
    part of an exact name and not ordinary question words (5+ letters): one edit per ~5 letters at most (OSA similarity
    >= 0.8, a swap of two letters = one edit) and one name clearly the closest (next name >= 0.05 lower)
  - a name shared by several drivers ("Hamilton": Duncan 1951-53, Lewis 2007-24) is narrowed by the question's years
    (drivers who raced in them); if more than one is left the extractor does not guess: it returns the candidates and
    clarifying_question() asks which one (the brief's rule). resolve_choice() reads the user's reply.
Names become IDs here; the queries never see names (D34).
"""
import re
import unicodedata
from collections import defaultdict

from rapidfuzz import process
from rapidfuzz.distance import OSA

# hand-made aliases (the brief asks for compact team aliases such as "redbull" or "mercedes amg")
CONSTRUCTOR_ALIASES = {"redbull": "red_bull", "red bull racing": "red_bull", "mercedes amg": "mercedes", "merc": "mercedes",
                       "aston": "aston_martin", "alpha tauri": "alphatauri", "toro rosso": "toro_rosso",
                       "haas": "haas", "alpine": "alpine", "sauber": "sauber", "racing point": "racing_point"}
# surnames that are also ordinary words: matched only when written with a capital ("Driver", not "which driver")
ORDINARY_WORD_SURNAMES = {"driver", "may", "speed", "love", "green", "rose", "bell", "brown"}
CIRCUIT_ALIASES = {"interlagos": "interlagos", "monaco": "monaco", "spa": "spa", "cota": "americas",
                   "yas marina": "yas_marina", "albert park": "albert_park", "baku": "baku", "jeddah": "jeddah"}
# words of F1 questions that must never be read as a misspelt name
COMMON_WORDS = set("""
which what when where who whom whose how many much more most less least best worst first last fastest slowest average
did does do was were is are has have had will would could should can the and for from with into than then that this
there their they them his her him she season seasons year years race races raced racing grand prix circuit circuits
track team teams driver drivers constructor constructors points point podium podiums pole poles position positions
place places finish finished finishing finishes start started starts starting grid qualifying qualified qualify lap laps
pit stop stops stopped wins win won winner winners result results score scored scoring record records ever career
debut born old age nationality between before after since until during each every total list show tell give
predict prediction chances chance would ahead often teammate teammates other more changed change about again order
reliable reliability retired retirement mechanical failure failures time times second seconds world champion
championship formula fastest compare versus against gained lost held home sprint tyre tyres compounds weather rain
over under single quickest slowest quick slow longest shortest stint stints rostrum outqualified qualifiers
entered entries entry nationalities country countries city located location where born birthday young younger older
""".split())
NOUN = {"driver": "driver", "driver2": "driver", "constructor": "team", "circuit": "circuit", "race": "race"}


def normalize(text):
    """Lower case, accents removed ("Räikkönen" -> "raikkonen"), so a name matches with or without them."""
    text = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in text if not unicodedata.combining(ch)).lower()


def load_lexicons(session):
    """Name -> candidate IDs for every entity type, read once from the graph (+ display names for clarifications)."""
    lex = {"driver": defaultdict(set), "constructor": defaultdict(set), "circuit": defaultdict(set),
           "gp": defaultdict(set), "nationality": set(), "driver_years": {}, "names": {}}
    for r in session.run("""MATCH (d:Driver)<-[:BY_DRIVER]-(:Result)-[:FOR_RACE]->(r:Race)
                            RETURN d.driverId AS id, d.forename AS f, d.surname AS s, d.nationality AS n,
                                   min(r.year) AS first, max(r.year) AS last"""):
        lex["driver"][normalize(f"{r['f']} {r['s']}")].add(r["id"])
        lex["driver"][normalize(r["s"])].add(r["id"])
        lex["driver_years"][r["id"]] = (r["first"], r["last"])
        lex["names"][("driver", r["id"])] = f"{r['f']} {r['s']} ({r['first']}-{r['last']})"
        lex["nationality"].add(r["n"])
    refs = {}
    for r in session.run("MATCH (c:Constructor) RETURN c.constructorId AS id, c.constructor_name AS n, c.constructorRef AS ref"):
        lex["constructor"][normalize(r["n"])].add(r["id"])
        lex["constructor"][normalize(r["ref"].replace("_", " "))].add(r["id"])
        lex["names"][("constructor", r["id"])] = r["n"]
        refs[r["ref"]] = r["id"]
    for alias, ref in CONSTRUCTOR_ALIASES.items():
        if ref in refs:
            lex["constructor"][alias].add(refs[ref])
    crefs = {}
    for r in session.run("MATCH (c:Circuit) RETURN c.circuitId AS id, c.circuit_name AS n, c.circuit_loc AS loc, c.circuitRef AS ref"):
        for key in (r["n"], r["loc"], r["ref"].replace("_", " ")):
            lex["circuit"][normalize(key)].add(r["id"])
        lex["names"][("circuit", r["id"])] = f"{r['n']} ({r['loc']})"
        crefs[r["ref"]] = r["id"]
    for alias, ref in CIRCUIT_ALIASES.items():
        if ref in crefs:
            lex["circuit"][alias].add(crefs[ref])
    lex["races"] = {}                                  # (year, normalized GP name) -> raceId; (year, circuitId) -> [raceIds]
    lex["races_at"] = defaultdict(list)
    for r in session.run("""MATCH (r:Race)-[:AT_CIRCUIT]->(c:Circuit)
                            RETURN r.raceId AS id, r.year AS y, r.name AS n, r.round AS rd, c.circuitId AS c"""):
        lex["races"][(r["y"], normalize(r["n"]))] = r["id"]
        lex["gp"][normalize(r["n"])].add(r["id"])
        lex["races_at"][(r["y"], r["c"])].append(r["id"])
        lex.setdefault("race_circuit", {})[r["id"]] = r["c"]
        lex.setdefault("race_year", {})[r["id"]] = r["y"]
        lex["names"][("race", r["id"])] = f"{r['y']} {r['n']} (round {r['rd']})"
    # words that are never typo candidates: ordinary question words + words of GP names and nationalities
    lex["common"] = set(COMMON_WORDS) | {w for name in lex["gp"] for w in name.split()} | \
                    {normalize(n) for n in lex["nationality"]}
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
    """Exact names, longest first, so "Max Verstappen" wins over "Verstappen"; returns [(name, ids)]."""
    t, found = normalize(text), []
    for name in sorted(lexicon, key=len, reverse=True):
        if re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", t):
            if not any(name in other for other, _ in found):           # skip a surname inside a found full name
                found.append((name, set(lexicon[name])))
    return found


def words_of(text):
    return re.findall(r"[a-z]+", re.sub(r"'s\b", "", normalize(text)))


def find_typos(text, lexicon, skip):
    """Misspelt names: one word (or two, for "Lewis Hamiltn") clearly closest to one name; returns [(name, ids)].
    `skip` = ordinary words + words already part of an exact name."""
    words = words_of(text)
    pieces = [w for w in words if len(w) >= 5 and w not in skip]
    pieces += [f"{a} {b}" for a, b in zip(words, words[1:]) if a not in skip and b not in skip and len(a + b) >= 9]
    found = []
    for piece in pieces:
        best = process.extract(piece, lexicon.keys(), scorer=OSA.normalized_similarity, score_cutoff=0.8, limit=2)
        if not best:
            continue
        clear = len(best) == 1 or best[0][1] - best[1][1] >= 0.05
        if clear and not any(best[0][0] in name or name in best[0][0] for name, _ in found):
            found.append((best[0][0], set(lexicon[best[0][0]])))
    return found


def raced_in(lex, driver_id, years):
    first, last = lex["driver_years"].get(driver_id, (None, None))
    low = years.get("season", years.get("year_from"))
    high = years.get("season", years.get("year_to"))
    return first is not None and (low is None or last >= low) and (high is None or first <= high)


def extract(text, lex):
    """Returns {"entities": slot -> ID or value, "ambiguous": slot -> [candidate IDs], "typos": [(slot, matched name)]}."""
    years = parse_years(text)
    entities, ambiguous, typos = dict(years), {}, []
    t = normalize(text)
    exact = {kind: find_names(text, lex[kind]) for kind in ("driver", "constructor", "circuit", "gp")}
    skip = lex["common"] | {w for found in exact.values() for name, _ in found for w in name.split()}

    def names(kind):
        fixed = find_typos(text, lex[kind], skip)
        typos.extend((kind, name) for name, _ in fixed)
        return exact[kind] + fixed

    drivers = []
    for name, ids in names("driver"):
        if " " not in name and name in lex["constructor"]:      # "Williams", "McLaren": the team, not a 1960s driver
            continue
        if name in ORDINARY_WORD_SURNAMES and not re.search(rf"\b{name.capitalize()}\b", text):
            continue                                            # "which driver gained..." is not Paddy Driver
        narrowed = {i for i in ids if raced_in(lex, i, years)} or ids
        drivers.append((name, narrowed))
    # order of appearance in the question decides driver / driver2 (a typo is placed by its first word)
    drivers.sort(key=lambda item: t.find(item[0]) if t.find(item[0]) >= 0 else t.find(item[0].split()[0][:4]))
    for slot, (name, ids) in zip(("driver", "driver2"), drivers):
        if len(ids) == 1:
            entities[slot] = next(iter(ids))
        else:
            ambiguous[slot] = sorted(ids)
    circuit_names = []
    for slot in ("circuit", "constructor"):                     # circuits first: "Red Bull Ring" is not the team
        found = [(n, ids) for n, ids in names(slot) if not any(n == d or n in d.split() for d, _ in drivers)
                 and not any(n in c for c in circuit_names)]
        if slot == "circuit":
            circuit_names = [n for n, _ in found]
        if found:
            ids = found[0][1]
            if len(ids) == 1:
                entities[slot] = next(iter(ids))
            else:
                ambiguous[slot] = sorted(ids)
    without_gp = t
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
    return {"entities": entities, "ambiguous": ambiguous, "typos": typos}


def describe(lex, slot, entity_id):
    kind = "driver" if slot.startswith("driver") else slot
    return lex["names"].get((kind, entity_id), str(entity_id))


def clarifying_question(ambiguous, lex):
    """The question the assistant asks for the first ambiguous slot, e.g.
    "Which driver do you mean: Jos Verstappen (1994-2003) or Max Verstappen (2015-2024)?" (None if nothing is ambiguous)."""
    for slot, ids in ambiguous.items():
        options = [describe(lex, slot, i) for i in ids]
        listed = ", ".join(options[:-1]) + " or " + options[-1]
        return slot, f"Which {NOUN.get(slot, slot)} do you mean: {listed}?"
    return None


def resolve_choice(reply, slot, ids, lex):
    """Reads the reply to a clarifying question ("Max", "the second one", "Ralf Schumacher", "2015") -> one ID or None."""
    r = normalize(reply)
    said = set(re.findall(r"[a-z]+", r))
    ordinals = {"first": 0, "1": 0, "second": 1, "2": 1, "third": 2, "3": 2}
    label_words = {i: set(re.findall(r"[a-z]+", normalize(describe(lex, slot, i)).split("(")[0])) for i in ids}
    shared = set.intersection(*label_words.values()) if label_words else set()      # e.g. "verstappen"
    hits = [i for i in ids if said & (label_words[i] - shared - COMMON_WORDS)]      # e.g. "max", "styrian"
    if len(hits) == 1:
        return hits[0]
    years = [int(y) for y in re.findall(rf"\b{YEAR}\b", r)]
    if years and slot.startswith("driver"):
        hits = [i for i in ids if lex["driver_years"][i][0] <= years[0] <= lex["driver_years"][i][1]]
        if len(hits) == 1:
            return hits[0]
    for word, index in ordinals.items():
        if re.search(rf"\b{word}\b", r) and index < len(ids):
            return ids[index]
    return None
