"""Cypher templates of the graph retrieval layer (Phase 1, step 1.2).

One template per (intent, query) of retrieval/intents.py; the LLM query selector (retrieval/query_selector.py) picks
which one runs. Every template follows the same rules:
  * Only parameters ($driver, $season ...): user text is never put into the Cypher. Parameters are IDs and years
    (decision D34).
  * Milestone 2 labels, relationship names and directions; named columns.
  * Ends with LIMIT or returns one aggregated row (decision D35): a race's podium and top 10, rankings 10,
    full lists 30. A list row also carries the list's total, so a cut list says "30 of 59".
  * Counting rules of decision D9:
      win = position 1; podium = position 1-3; a start = any entry except Did not qualify / Did not prequalify /
      Withdrew ($non_start); races are counted with DISTINCT (shared cars); average finish = positionOrder over every
      start; pole = qualifying position 1; places gained = grid - position.
  * Rules for the data quirks that our 44 evaluation questions touch (decision D44, team choice 4 Dec):
      D36: a pit stop counts only if it lasted under 5 minutes ($max_stop_ms); longer ones are cars waiting in the pit
           lane during a red flag (the FIA restart procedure alone starts with a 10-minute signal);
      D40: reliability is returned two ways: classified finishes and mechanical failures ($mechanical, the status
           groups of Milestone 1).
    Every other quirk the questions do not touch is shown as the graph stores it ("for now").
  * Queries that show a subgraph (decision D10) also have a "subgraph" query that returns paths (at most 20 records)
    for the drawing, node table, edge table and relationship statements of the chat's retrieval trace.

A missing optional slot is passed as null and every filter reads "($x IS NULL OR ...)", so one template answers a
season, a range of years or the whole career. A season is turned into year_from = year_to = season.

Run the examples against the graph:   .venv\\Scripts\\python scripts\\check_templates.py
"""
from neo4j.graph import Path

from retrieval.intents import INTENTS

SLOTS = ["driver", "driver2", "constructor", "circuit", "race", "season", "year_from", "year_to", "nationality"]
NON_START = ["Did not qualify", "Did not prequalify", "Withdrew"]
MAX_STOP_MS = 300_000          # D36: stops of 5 minutes or more are red-flag waits (or rare long repairs), not counted
# D40: statuses that mean a mechanical failure (the status groups of Milestone 1, DE question Q3)
MECHANICAL = ["Engine", "Power Unit", "Gearbox", "Transmission", "Clutch", "Drivetrain", "Driveshaft", "Differential",
              "Brakes", "Brake duct", "Suspension", "Hydraulics", "Electrical", "Electronics", "Battery", "ERS", "Turbo",
              "Power loss", "Exhaust", "Throttle", "Spark plugs", "Oil leak", "Oil pressure", "Water leak",
              "Water pressure", "Water pump", "Radiator", "Cooling system", "Overheating", "Fuel pressure", "Fuel leak",
              "Fuel system", "Fuel pump", "Wheel", "Wheel nut", "Puncture", "Tyre", "Tyre puncture", "Front wing",
              "Rear wing", "Undertray", "Steering", "Vibrations", "Seat", "Mechanical", "Technical", "Fire",
              "Safety belt"]

# ---------------------------------------------------------------------------------------------------------------
# Shared MATCH parts (plain text, no user input). Each template below adds its own RETURN.
# ---------------------------------------------------------------------------------------------------------------
YEARS = "($year_from IS NULL OR se.year >= $year_from) AND ($year_to IS NULL OR se.year <= $year_to)"

DRIVER_STARTS = """
MATCH (d:Driver {driverId: $driver})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit),
      (r)-[:IN_SEASON]->(se:Season), (res)-[:HAS_STATUS]->(st:Status)
WHERE NOT st.status IN $non_start
  AND ($circuit IS NULL OR c.circuitId = $circuit)
  AND """ + YEARS

TEAM_STARTS = """
MATCH (co:Constructor {constructorId: $constructor})<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit),
      (r)-[:IN_SEASON]->(se:Season), (res)-[:HAS_STATUS]->(st:Status)
WHERE NOT st.status IN $non_start
  AND ($circuit IS NULL OR c.circuitId = $circuit)
  AND """ + YEARS

SHARED_RACES = """
MATCH (a:Driver {driverId: $driver})<-[:BY_DRIVER]-(ra:Result)-[:FOR_RACE]->(r:Race)<-[:FOR_RACE]-(rb:Result)-[:BY_DRIVER]->(b:Driver {driverId: $driver2}),
      (r)-[:IN_SEASON]->(se:Season), (ra)-[:FOR_CONSTRUCTOR]->(ca:Constructor), (rb)-[:FOR_CONSTRUCTOR]->(cb:Constructor),
      (ra)-[:HAS_STATUS]->(sa:Status), (rb)-[:HAS_STATUS]->(sb:Status)
WHERE NOT sa.status IN $non_start AND NOT sb.status IN $non_start
  AND ($constructor IS NULL OR (ca.constructorId = $constructor AND cb.constructorId = $constructor))
  AND """ + YEARS

DRIVER = "d.forename + ' ' + d.surname"
SPAN = "min(se.year) AS first_season, max(se.year) AS last_season"
# fastestLapTime is text such as "1:26.103" (or "55.404"); turn it into seconds to compare laps
LAP_SECONDS = ("CASE WHEN res.fastestLapTime CONTAINS ':' "
               "THEN toInteger(split(res.fastestLapTime, ':')[0]) * 60 + toFloat(split(res.fastestLapTime, ':')[1]) "
               "ELSE toFloat(res.fastestLapTime) END")


def template(cypher, subgraph=None):
    return {"cypher": cypher.strip(), "subgraph": subgraph.strip() if subgraph else None}


TEMPLATES = {
    # ----------------------------------------------------------------------------------------- driver_performance
    ("driver_performance", "wins"): template(DRIVER_STARTS + f"""
RETURN {DRIVER} AS driver, count(DISTINCT CASE WHEN res.position = 1 THEN r END) AS wins,
       count(DISTINCT r) AS starts, {SPAN}"""),
    ("driver_performance", "podiums"): template(DRIVER_STARTS + f"""
RETURN {DRIVER} AS driver, count(DISTINCT CASE WHEN res.position <= 3 THEN r END) AS podiums,
       count(DISTINCT r) AS starts, {SPAN}"""),
    ("driver_performance", "points"): template(DRIVER_STARTS + f"""
RETURN {DRIVER} AS driver, sum(res.points) AS points, count(DISTINCT r) AS starts, {SPAN}"""),
    ("driver_performance", "starts"): template(DRIVER_STARTS + f"""
RETURN {DRIVER} AS driver, count(DISTINCT r) AS starts, {SPAN}"""),
    ("driver_performance", "avg_finish"): template(DRIVER_STARTS + f"""
RETURN {DRIVER} AS driver, round(avg(res.positionOrder), 2) AS avg_finish, count(DISTINCT r) AS starts, {SPAN}"""),
    ("driver_performance", "summary"): template(DRIVER_STARTS + f"""
RETURN {DRIVER} AS driver, count(DISTINCT r) AS starts,
       count(DISTINCT CASE WHEN res.position = 1 THEN r END) AS wins,
       count(DISTINCT CASE WHEN res.position <= 3 THEN r END) AS podiums,
       sum(res.points) AS points, round(avg(res.positionOrder), 2) AS avg_finish, {SPAN}"""),
    ("driver_performance", "results_list"): template(DRIVER_STARTS + f"""
MATCH (res)-[:FOR_CONSTRUCTOR]->(co:Constructor)
WITH d, r, c, se, res, st, co ORDER BY r.date
WITH d, collect({{season: se.year, race: r.name, circuit: c.circuit_name, team: co.constructor_name, grid: res.grid,
                 finish: res.positionText, points: res.points, status: st.status}}) AS rows
UNWIND rows AS row
RETURN {DRIVER} AS driver, row.season AS season, row.race AS race, row.circuit AS circuit, row.team AS team,
       row.grid AS grid, row.finish AS finish, row.points AS points, row.status AS status, size(rows) AS total_results
LIMIT 30""", subgraph="""
MATCH p = (d:Driver {driverId: $driver})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit),
      (r)-[:IN_SEASON]->(se:Season), (res)-[:HAS_STATUS]->(st:Status)
WHERE NOT st.status IN $non_start
  AND ($circuit IS NULL OR c.circuitId = $circuit)
  AND """ + YEARS + """
MATCH q = (res)-[:FOR_CONSTRUCTOR]->(:Constructor)
WITH p, q, r ORDER BY r.date
RETURN p, q
LIMIT 20"""),

    # ------------------------------------------------------------------------------------ constructor_performance
    ("constructor_performance", "reliability"): template(TEAM_STARTS + f"""
WITH co, count(res) AS car_starts,
     count(CASE WHEN st.status = 'Finished' OR st.status STARTS WITH '+' THEN 1 END) AS classified_finishes,
     count(CASE WHEN st.status IN $mechanical THEN 1 END) AS mechanical_failures, {SPAN}
RETURN co.constructor_name AS constructor, car_starts, classified_finishes,
       round(toFloat(classified_finishes) / car_starts, 4) AS finish_rate, mechanical_failures,
       round(toFloat(mechanical_failures) / car_starts, 4) AS mechanical_failure_rate, first_season, last_season"""),
    ("constructor_performance", "podiums"): template(TEAM_STARTS + f"""
RETURN co.constructor_name AS constructor, count(CASE WHEN res.position <= 3 THEN 1 END) AS podium_finishes,
       count(DISTINCT r) AS races, {SPAN}"""),
    ("constructor_performance", "wins"): template(TEAM_STARTS + f"""
RETURN co.constructor_name AS constructor, count(CASE WHEN res.position = 1 THEN 1 END) AS wins,
       count(DISTINCT r) AS races, {SPAN}"""),
    ("constructor_performance", "points"): template(TEAM_STARTS + f"""
RETURN co.constructor_name AS constructor, sum(res.points) AS points, count(DISTINCT r) AS races, {SPAN}"""),
    ("constructor_performance", "summary"): template(TEAM_STARTS + f"""
RETURN co.constructor_name AS constructor, count(DISTINCT r) AS races,
       count(CASE WHEN res.position = 1 THEN 1 END) AS wins,
       count(CASE WHEN res.position <= 3 THEN 1 END) AS podium_finishes, sum(res.points) AS points, {SPAN}"""),

    # ----------------------------------------------------------------------------------------------- head_to_head
    ("head_to_head", "ahead"): template(SHARED_RACES + f"""
RETURN a.forename + ' ' + a.surname AS driver_1, b.forename + ' ' + b.surname AS driver_2,
       count(DISTINCT r) AS shared_races,
       count(CASE WHEN ra.positionOrder < rb.positionOrder THEN 1 END) AS driver_1_ahead,
       count(CASE WHEN rb.positionOrder < ra.positionOrder THEN 1 END) AS driver_2_ahead,
       collect(DISTINCT CASE WHEN ca = cb THEN ca.constructor_name END) AS teams_as_teammates, {SPAN}"""),
    ("head_to_head", "points"): template(SHARED_RACES + f"""
RETURN a.forename + ' ' + a.surname AS driver_1, b.forename + ' ' + b.surname AS driver_2,
       count(DISTINCT r) AS shared_races, sum(ra.points) AS driver_1_points, sum(rb.points) AS driver_2_points,
       collect(DISTINCT CASE WHEN ca = cb THEN ca.constructor_name END) AS teams_as_teammates, {SPAN}"""),
    ("head_to_head", "qualifying"): template("""
MATCH (a:Driver {driverId: $driver})<-[:BY_DRIVER]-(qa:Qualifying)-[:FOR_RACE]->(r:Race)<-[:FOR_RACE]-(qb:Qualifying)-[:BY_DRIVER]->(b:Driver {driverId: $driver2}),
      (r)-[:IN_SEASON]->(se:Season), (qa)-[:FOR_CONSTRUCTOR]->(ca:Constructor), (qb)-[:FOR_CONSTRUCTOR]->(cb:Constructor)
WHERE ($constructor IS NULL OR (ca.constructorId = $constructor AND cb.constructorId = $constructor))
  AND """ + YEARS + f"""
RETURN a.forename + ' ' + a.surname AS driver_1, b.forename + ' ' + b.surname AS driver_2,
       count(DISTINCT r) AS shared_qualifying_sessions,
       count(CASE WHEN qa.position < qb.position THEN 1 END) AS driver_1_ahead,
       count(CASE WHEN qb.position < qa.position THEN 1 END) AS driver_2_ahead, {SPAN}"""),
    ("head_to_head", "races_list"): template(SHARED_RACES + f"""
  AND ra.positionOrder < rb.positionOrder
WITH a, b, r, se, ra, rb, ca ORDER BY r.date
WITH a, b, collect({{season: se.year, race: r.name, team: ca.constructor_name,
                    finish_1: ra.positionText, finish_2: rb.positionText}}) AS rows
UNWIND rows AS row
RETURN a.forename + ' ' + a.surname AS driver_1, b.forename + ' ' + b.surname AS driver_2,
       row.season AS season, row.race AS race, row.team AS driver_1_team,
       row.finish_1 AS driver_1_finish, row.finish_2 AS driver_2_finish, size(rows) AS total_races
LIMIT 30""", subgraph="""
MATCH p = (a:Driver {driverId: $driver})<-[:BY_DRIVER]-(ra:Result)-[:FOR_RACE]->(r:Race)<-[:FOR_RACE]-(rb:Result)-[:BY_DRIVER]->(b:Driver {driverId: $driver2}),
      (r)-[:IN_SEASON]->(se:Season), (ra)-[:FOR_CONSTRUCTOR]->(ca:Constructor), (rb)-[:FOR_CONSTRUCTOR]->(cb:Constructor),
      (ra)-[:HAS_STATUS]->(sa:Status), (rb)-[:HAS_STATUS]->(sb:Status)
WHERE NOT sa.status IN $non_start AND NOT sb.status IN $non_start
  AND ($constructor IS NULL OR (ca.constructorId = $constructor AND cb.constructorId = $constructor))
  AND """ + YEARS + """
  AND ra.positionOrder < rb.positionOrder
WITH p, r ORDER BY r.date
RETURN p
LIMIT 20"""),

    # ------------------------------------------------------------------------------------------------- race_facts
    ("race_facts", "circuit_location"): template("""
MATCH (c:Circuit {circuitId: $circuit})
RETURN c.circuit_name AS circuit, c.circuit_loc AS location, c.circuit_country AS country,
       c.lat AS latitude, c.lng AS longitude
LIMIT 1"""),
    ("race_facts", "circuit_race_count"): template("""
MATCH (c:Circuit {circuitId: $circuit})<-[:AT_CIRCUIT]-(r:Race)-[:IN_SEASON]->(se:Season)
WHERE """ + YEARS + f"""
RETURN c.circuit_name AS circuit, count(r) AS races, {SPAN}"""),
    ("race_facts", "races_at_circuit"): template("""
MATCH (c:Circuit {circuitId: $circuit})<-[:AT_CIRCUIT]-(r:Race)-[:IN_SEASON]->(se:Season)
WHERE """ + YEARS + """
OPTIONAL MATCH (r)<-[:FOR_RACE]-(w:Result {position: 1})-[:BY_DRIVER]->(wd:Driver)
WITH c, r, se, collect(wd.forename + ' ' + wd.surname) AS winners ORDER BY r.date
WITH c, collect({season: se.year, race: r.name, date: r.date, winners: winners}) AS rows
UNWIND rows AS row
RETURN c.circuit_name AS circuit, row.season AS season, row.race AS race, row.date AS date,
       row.winners AS winner, size(rows) AS total_races
LIMIT 30""", subgraph="""
MATCH p = (c:Circuit {circuitId: $circuit})<-[:AT_CIRCUIT]-(r:Race)-[:IN_SEASON]->(se:Season)
WHERE """ + YEARS + """
WITH p, r ORDER BY r.date
RETURN p
LIMIT 20"""),
    # shows every row the graph has for positions 1-3 (in 18 races of 1950-60 that is more than 3 rows), so the
    # LIMIT is 10, not 3: a LIMIT of 3 would hide rows of the graph (decision D39, "for now": graph output as is)
    ("race_facts", "podium"): template(f"""
MATCH (r:Race {{raceId: $race}})-[:AT_CIRCUIT]->(c:Circuit), (r)<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver),
      (res)-[:FOR_CONSTRUCTOR]->(co:Constructor)
WHERE res.position <= 3
RETURN r.year AS season, r.name AS race, c.circuit_name AS circuit, res.position AS position,
       {DRIVER} AS driver, co.constructor_name AS team, res.time AS race_time
ORDER BY position, driver
LIMIT 10""", subgraph="""
MATCH p1 = (res:Result)-[:FOR_RACE]->(r:Race {raceId: $race})-[:AT_CIRCUIT]->(:Circuit)
WHERE res.position <= 3
MATCH p2 = (res)-[:BY_DRIVER]->(:Driver), p3 = (res)-[:FOR_CONSTRUCTOR]->(:Constructor)
WITH p1, p2, p3, res ORDER BY res.position
RETURN p1, p2, p3
LIMIT 20"""),
    ("race_facts", "winner"): template(f"""
MATCH (r:Race {{raceId: $race}})-[:AT_CIRCUIT]->(c:Circuit), (r)<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver),
      (res)-[:FOR_CONSTRUCTOR]->(co:Constructor)
WHERE res.position = 1
RETURN r.year AS season, r.name AS race, c.circuit_name AS circuit, {DRIVER} AS driver,
       co.constructor_name AS team, res.time AS race_time, res.grid AS started_from
LIMIT 3""", subgraph="""
MATCH p1 = (res:Result)-[:FOR_RACE]->(r:Race {raceId: $race})-[:AT_CIRCUIT]->(:Circuit)
WHERE res.position = 1
MATCH p2 = (res)-[:BY_DRIVER]->(:Driver), p3 = (res)-[:FOR_CONSTRUCTOR]->(:Constructor)
RETURN p1, p2, p3
LIMIT 20"""),

    # -------------------------------------------------------------------------------------------- qualifying_grid
    # places gained = grid - position exactly as stored ("for now": no recode of grid 0, decision D38); a driver with
    # no classified position has a null gain, which max() skips
    ("qualifying_grid", "most_gained"): template(f"""
MATCH (r:Race {{raceId: $race}})<-[:FOR_RACE]-(res:Result)
WITH r, max(res.grid - res.position) AS best
MATCH (r)<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver), (res)-[:FOR_CONSTRUCTOR]->(co:Constructor)
WHERE res.grid - res.position = best
RETURN r.year AS season, r.name AS race, {DRIVER} AS driver, co.constructor_name AS team,
       res.grid AS grid, res.position AS finish, best AS places_gained
ORDER BY finish
LIMIT 10"""),
    ("qualifying_grid", "q3"): template(f"""
MATCH (d:Driver {{driverId: $driver}})<-[:BY_DRIVER]-(q:Qualifying)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(se:Season)
WHERE {YEARS}
RETURN {DRIVER} AS driver, count(q.q3) AS q3_appearances, count(q) AS qualifying_sessions, {SPAN}"""),
    ("qualifying_grid", "poles_count"): template(f"""
MATCH (d:Driver {{driverId: $driver}})<-[:BY_DRIVER]-(q:Qualifying)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit),
      (r)-[:IN_SEASON]->(se:Season)
WHERE ($circuit IS NULL OR c.circuitId = $circuit) AND {YEARS}
RETURN {DRIVER} AS driver, count(CASE WHEN q.position = 1 THEN 1 END) AS poles,
       count(q) AS qualifying_sessions, {SPAN}"""),
    ("qualifying_grid", "pole_sitter"): template(f"""
MATCH (r:Race {{raceId: $race}})-[:AT_CIRCUIT]->(c:Circuit),
      (r)<-[:FOR_RACE]-(q:Qualifying {{position: 1}})-[:BY_DRIVER]->(d:Driver), (q)-[:FOR_CONSTRUCTOR]->(co:Constructor)
RETURN r.year AS season, r.name AS race, c.circuit_name AS circuit, {DRIVER} AS driver,
       co.constructor_name AS team, coalesce(q.q3, q.q2, q.q1) AS best_time
LIMIT 1""", subgraph="""
MATCH p1 = (q:Qualifying {position: 1})-[:FOR_RACE]->(r:Race {raceId: $race})-[:AT_CIRCUIT]->(:Circuit)
MATCH p2 = (q)-[:BY_DRIVER]->(:Driver), p3 = (q)-[:FOR_CONSTRUCTOR]->(:Constructor)
RETURN p1, p2, p3
LIMIT 20"""),
    ("qualifying_grid", "qualifying_order"): template(f"""
MATCH (r:Race {{raceId: $race}})<-[:FOR_RACE]-(q:Qualifying)-[:BY_DRIVER]->(d:Driver), (q)-[:FOR_CONSTRUCTOR]->(co:Constructor)
RETURN r.year AS season, r.name AS race, q.position AS position, {DRIVER} AS driver, co.constructor_name AS team,
       q.q1 AS q1, q.q2 AS q2, q.q3 AS q3
ORDER BY position
LIMIT 10""", subgraph="""
MATCH p1 = (q:Qualifying)-[:FOR_RACE]->(r:Race {raceId: $race})
MATCH p2 = (q)-[:BY_DRIVER]->(:Driver), p3 = (q)-[:FOR_CONSTRUCTOR]->(:Constructor)
WITH p1, p2, p3, q ORDER BY q.position
RETURN p1, p2, p3
LIMIT 10"""),

    # -------------------------------------------------------------------------------------------------- pit_stops
    ("pit_stops", "fastest_stop"): template(f"""
MATCH (r:Race {{raceId: $race}})<-[:FOR_RACE]-(p:PitStop)
WHERE p.milliseconds < $max_stop_ms
WITH r, min(p.milliseconds) AS best
MATCH (r)<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)
WHERE p.milliseconds = best
OPTIONAL MATCH (d)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r), (res)-[:FOR_CONSTRUCTOR]->(co:Constructor)
RETURN r.year AS season, r.name AS race, {DRIVER} AS driver, co.constructor_name AS team,
       p.lap AS lap, p.stop AS stop_number, p.duration AS pit_lane_time_s
LIMIT 10"""),
    ("pit_stops", "avg_stops"): template("""
MATCH (r:Race {raceId: $race})<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)
WHERE p.milliseconds < $max_stop_ms
WITH r, d, count(p) AS stops
RETURN r.year AS season, r.name AS race, round(avg(stops), 2) AS avg_stops_per_driver,
       count(d) AS drivers_who_stopped, sum(stops) AS total_stops, max(stops) AS most_stops_by_one_driver"""),
    ("pit_stops", "stops_list"): template(f"""
MATCH (d:Driver {{driverId: $driver}})<-[:BY_DRIVER]-(p:PitStop)-[:FOR_RACE]->(r:Race {{raceId: $race}})
WHERE p.milliseconds < $max_stop_ms
RETURN r.year AS season, r.name AS race, {DRIVER} AS driver, p.stop AS stop_number, p.lap AS lap,
       p.time AS time_of_day, p.duration AS pit_lane_time_s
ORDER BY stop_number
LIMIT 10""", subgraph="""
MATCH path = (d:Driver {driverId: $driver})<-[:BY_DRIVER]-(p:PitStop)-[:FOR_RACE]->(r:Race {raceId: $race})
WHERE p.milliseconds < $max_stop_ms
WITH path, p ORDER BY p.stop
RETURN path
LIMIT 20"""),
    ("pit_stops", "stop_count"): template(f"""
MATCH (d:Driver {{driverId: $driver}})<-[:BY_DRIVER]-(p:PitStop)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(se:Season)
WHERE p.milliseconds < $max_stop_ms AND ($race IS NULL OR r.raceId = $race) AND {YEARS}
RETURN {DRIVER} AS driver, count(p) AS pit_stops, count(DISTINCT r) AS races_with_stops,
       round(toFloat(count(p)) / count(DISTINCT r), 2) AS stops_per_race, {SPAN}"""),

    # --------------------------------------------------------------------------------------------- season_history
    ("season_history", "team_changes"): template("""
MATCH (d:Driver)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(se:Season),
      (res)-[:FOR_CONSTRUCTOR]->(co:Constructor)
WHERE se.year IN [$year_from, $year_to]
WITH d, se.year AS season, co, count(res) AS entries ORDER BY entries DESC, co.constructorId
WITH d, season, collect(co)[0] AS main_team
WITH d, collect({season: season, team: main_team}) AS seasons
WHERE size(seasons) = 2
WITH d, [x IN seasons WHERE x.season = $year_from][0].team AS team_from,
        [x IN seasons WHERE x.season = $year_to][0].team AS team_to
WHERE team_from <> team_to
WITH d, team_from, team_to ORDER BY d.surname, d.forename
WITH collect({driver: d.forename + ' ' + d.surname, team_from: team_from.constructor_name,
              team_to: team_to.constructor_name}) AS rows
UNWIND rows AS row
RETURN row.driver AS driver, row.team_from AS team_in_first_season, row.team_to AS team_in_second_season,
       size(rows) AS total_drivers
LIMIT 30""", subgraph="""
MATCH (d:Driver)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(se:Season),
      (res)-[:FOR_CONSTRUCTOR]->(co:Constructor)
WHERE se.year IN [$year_from, $year_to]
WITH d, se.year AS season, co, count(res) AS entries ORDER BY entries DESC, co.constructorId
WITH d, season, collect(co)[0] AS main_team
WITH d, collect({season: season, team: main_team}) AS seasons
WHERE size(seasons) = 2
WITH d, [x IN seasons WHERE x.season = $year_from][0].team AS team_from,
        [x IN seasons WHERE x.season = $year_to][0].team AS team_to
WHERE team_from <> team_to
WITH d, team_from, team_to ORDER BY d.surname LIMIT 20
MATCH p = (d)<-[:BY_DRIVER]-(res:Result)-[:FOR_CONSTRUCTOR]->(co:Constructor),
      q = (res)-[:FOR_RACE]->(:Race)-[:IN_SEASON]->(se:Season)
WHERE (se.year = $year_from AND co = team_from) OR (se.year = $year_to AND co = team_to)
WITH d, se, collect([p, q])[0] AS one
RETURN one[0] AS p, one[1] AS q
LIMIT 40"""),
    ("season_history", "points_leader"): template(f"""
MATCH (d:Driver)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(se:Season {{year: $season}})
WITH d, sum(res.points) AS points, count(CASE WHEN res.position = 1 THEN 1 END) AS wins
RETURN {DRIVER} AS driver, points, wins
ORDER BY points DESC, wins DESC, driver
LIMIT 10"""),
    ("season_history", "race_count"): template("""
MATCH (r:Race)-[:IN_SEASON]->(se:Season {year: $season})
RETURN se.year AS season, count(r) AS races, min(r.date) AS first_race_date, max(r.date) AS last_race_date"""),
    ("season_history", "drivers_list"): template(f"""
MATCH (d:Driver)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(se:Season {{year: $season}}),
      (res)-[:FOR_CONSTRUCTOR]->(co:Constructor), (res)-[:HAS_STATUS]->(st:Status)
WHERE NOT st.status IN $non_start
  AND ($nationality IS NULL OR d.nationality = $nationality)
  AND ($constructor IS NULL OR co.constructorId = $constructor)
WITH d, collect(DISTINCT co.constructor_name) AS teams, count(DISTINCT r) AS starts
ORDER BY starts DESC, d.surname, d.forename
WITH collect({{driver: {DRIVER}, nationality: d.nationality, teams: teams, starts: starts}}) AS rows
UNWIND rows AS row
RETURN row.driver AS driver, row.nationality AS nationality, row.teams AS teams, row.starts AS starts,
       size(rows) AS total_drivers
LIMIT 30""", subgraph="""
MATCH (d:Driver)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(se:Season {year: $season}),
      (res)-[:FOR_CONSTRUCTOR]->(co:Constructor), (res)-[:HAS_STATUS]->(st:Status)
WHERE NOT st.status IN $non_start
  AND ($nationality IS NULL OR d.nationality = $nationality)
  AND ($constructor IS NULL OR co.constructorId = $constructor)
WITH d, res, r, co, se ORDER BY r.date
WITH d, collect([res, r, co, se])[0] AS first
WITH d, first[0] AS res, first[1] AS r ORDER BY d.surname LIMIT 20
MATCH p = (d)<-[:BY_DRIVER]-(res)-[:FOR_CONSTRUCTOR]->(:Constructor), q = (res)-[:FOR_RACE]->(r)-[:IN_SEASON]->(:Season)
RETURN p, q
LIMIT 20"""),

    # ----------------------------------------------------------------------------------------------- fastest_laps
    ("fastest_laps", "circuit_record"): template(f"""
MATCH (c:Circuit {{circuitId: $circuit}})<-[:AT_CIRCUIT]-(r:Race)<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver),
      (r)-[:IN_SEASON]->(se:Season)
WHERE res.fastestLapTime IS NOT NULL AND {YEARS}
WITH c, r, se, d, res, {LAP_SECONDS} AS seconds
ORDER BY seconds
RETURN c.circuit_name AS circuit, {DRIVER} AS driver, se.year AS season, r.name AS race,
       res.fastestLapTime AS lap_time
LIMIT 1"""),
    ("fastest_laps", "fl_list"): template(f"""
MATCH (d:Driver {{driverId: $driver}})<-[:BY_DRIVER]-(res:Result {{rank: 1}})-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(se:Season)
WHERE se.year >= 2004 AND {YEARS}
WITH d, r, se, res ORDER BY r.date
WITH d, collect({{season: se.year, race: r.name, lap_time: res.fastestLapTime, lap: res.fastestLap}}) AS rows
UNWIND rows AS row
RETURN {DRIVER} AS driver, row.season AS season, row.race AS race, row.lap_time AS lap_time, row.lap AS lap,
       size(rows) AS total_fastest_laps
LIMIT 30""", subgraph=f"""
MATCH p = (d:Driver {{driverId: $driver}})<-[:BY_DRIVER]-(res:Result {{rank: 1}})-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(:Circuit),
      (r)-[:IN_SEASON]->(se:Season)
WHERE se.year >= 2004 AND {YEARS}
WITH p, r ORDER BY r.date
RETURN p
LIMIT 20"""),
    ("fastest_laps", "count"): template(DRIVER_STARTS + f"""
  AND se.year >= 2004
RETURN {DRIVER} AS driver, count(CASE WHEN res.rank = 1 THEN 1 END) AS fastest_laps,
       count(DISTINCT r) AS starts, {SPAN}"""),
    ("fastest_laps", "top_team"): template(f"""
MATCH (co:Constructor)<-[:FOR_CONSTRUCTOR]-(res:Result {{rank: 1}})-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(se:Season)
WHERE se.year >= 2004 AND {YEARS}
RETURN co.constructor_name AS team, count(res) AS fastest_laps, {SPAN}
ORDER BY fastest_laps DESC, team
LIMIT 10"""),
    ("fastest_laps", "top_driver"): template(f"""
MATCH (d:Driver)<-[:BY_DRIVER]-(res:Result {{rank: 1}})-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(se:Season)
WHERE se.year >= 2004 AND {YEARS}
RETURN {DRIVER} AS driver, count(res) AS fastest_laps, {SPAN}
ORDER BY fastest_laps DESC, driver
LIMIT 10"""),
    ("fastest_laps", "race_fastest"): template(f"""
MATCH (r:Race {{raceId: $race}})<-[:FOR_RACE]-(res:Result {{rank: 1}})-[:BY_DRIVER]->(d:Driver),
      (res)-[:FOR_CONSTRUCTOR]->(co:Constructor)
RETURN r.year AS season, r.name AS race, {DRIVER} AS driver, co.constructor_name AS team,
       res.fastestLapTime AS lap_time, res.fastestLap AS lap, res.fastestLapSpeed AS speed_kmh
LIMIT 1"""),

    # --------------------------------------------------------------------------------------------- driver_profile
    ("driver_profile", "age_first_win"): template(f"""
MATCH (d:Driver {{driverId: $driver}})<-[:BY_DRIVER]-(res:Result {{position: 1}})-[:FOR_RACE]->(r:Race)
WITH d, r ORDER BY r.date
WITH d, collect(r)[0] AS first_win
RETURN {DRIVER} AS driver, first_win.year AS season, first_win.name AS first_win, first_win.date AS date,
       d.dob AS born, duration.between(d.dob, first_win.date).years AS age_years,
       duration.between(d.dob, first_win.date).monthsOfYear AS plus_months
LIMIT 1"""),
    ("driver_profile", "debut"): template(f"""
MATCH (d:Driver {{driverId: $driver}})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit),
      (res)-[:FOR_CONSTRUCTOR]->(co:Constructor), (res)-[:HAS_STATUS]->(st:Status)
WHERE NOT st.status IN $non_start
WITH d, r, c, co, res ORDER BY r.date
WITH d, collect([r, c, co, res])[0] AS first
WITH d, first[0] AS r, first[1] AS c, first[2] AS co, first[3] AS res
RETURN {DRIVER} AS driver, r.year AS season, r.name AS race, r.date AS date, c.circuit_name AS circuit,
       c.circuit_country AS country, co.constructor_name AS team, res.grid AS grid, res.positionText AS finish,
       duration.between(d.dob, r.date).years AS age_years
LIMIT 1""", subgraph="""
MATCH (d:Driver {driverId: $driver})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race), (res)-[:HAS_STATUS]->(st:Status)
WHERE NOT st.status IN $non_start
WITH d, res, r ORDER BY r.date LIMIT 1
MATCH p = (d)<-[:BY_DRIVER]-(res)-[:FOR_RACE]->(r)-[:AT_CIRCUIT]->(:Circuit), q = (res)-[:FOR_CONSTRUCTOR]->(:Constructor)
RETURN p, q
LIMIT 20"""),
    ("driver_profile", "born"): template(f"""
MATCH (d:Driver {{driverId: $driver}})
RETURN {DRIVER} AS driver, d.dob AS born, d.nationality AS nationality
LIMIT 1"""),
    ("driver_profile", "nationality"): template(f"""
MATCH (d:Driver {{driverId: $driver}})
RETURN {DRIVER} AS driver, d.nationality AS nationality, d.code AS code, d.number AS number
LIMIT 1"""),
    ("driver_profile", "seasons"): template(f"""
MATCH (d:Driver {{driverId: $driver}})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(se:Season),
      (res)-[:HAS_STATUS]->(st:Status)
WHERE NOT st.status IN $non_start
RETURN {DRIVER} AS driver, count(DISTINCT se.year) AS seasons, {SPAN}, count(DISTINCT r) AS starts"""),
    ("driver_profile", "summary"): template(f"""
MATCH (d:Driver {{driverId: $driver}})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(se:Season),
      (res)-[:HAS_STATUS]->(st:Status)
WHERE NOT st.status IN $non_start
WITH d, r, se ORDER BY r.date
WITH d, collect(DISTINCT r) AS races, collect(DISTINCT se.year) AS seasons
RETURN {DRIVER} AS driver, d.dob AS born, d.nationality AS nationality,
       toString(races[0].year) + ' ' + races[0].name AS debut, toString(races[-1].year) + ' ' + races[-1].name AS last_race,
       size(seasons) AS seasons, size(races) AS starts
LIMIT 1"""),
}
# out_of_scope has no template (the assistant refuses); predict_podium uses the saved model (Phase 4).


def missing_slots(intent, query_id, entities):
    """Required slots of the query that the message did not give: the assistant asks for these."""
    return [slot for slot in INTENTS[intent]["queries"][query_id]["required"] if entities.get(slot) is None]


def build_params(entities):
    """Every slot is passed (null when missing); a single season becomes year_from = year_to = season."""
    params = {slot: entities.get(slot) for slot in SLOTS}
    if params["season"] is not None and params["year_from"] is None and params["year_to"] is None:
        params["year_from"] = params["year_to"] = params["season"]
    params["non_start"] = NON_START
    params["max_stop_ms"] = MAX_STOP_MS
    params["mechanical"] = MECHANICAL
    return params


def plain(value):
    """Neo4j dates -> 'YYYY-MM-DD' text, so rows can be logged as JSON and shown to the language model."""
    if isinstance(value, list):
        return [plain(v) for v in value]
    if hasattr(value, "iso_format"):
        return value.iso_format()
    return value


def run_template(session, intent, query_id, entities):
    """Run the template of (intent, query) with the entities. Returns (cypher, params, rows)."""
    cypher = TEMPLATES[(intent, query_id)]["cypher"]
    params = build_params(entities)
    rows = [{key: plain(value) for key, value in record.items()} for record in session.run(cypher, params)]
    return cypher, params, rows


def node_name(node):
    """A short readable name for a node in the drawing and the node table."""
    label = next(iter(node.labels))
    p = dict(node.items())
    names = {
        "Driver": f"{p.get('forename', '')} {p.get('surname', '')}".strip(),
        "Constructor": p.get("constructor_name"),
        "Circuit": p.get("circuit_name"),
        "Race": f"{p.get('year')} {p.get('name')}",
        "Season": str(p.get("year")),
        "Status": p.get("status"),
        "Result": f"Result {p.get('positionText')}",
        "Qualifying": f"Qualifying P{p.get('position')}",
        "PitStop": f"Pit stop {p.get('stop')} (lap {p.get('lap')})",
    }
    return label, names.get(label, label)


def run_subgraph(session, intent, query_id, entities):
    """Run the subgraph query of a list-type query. Returns nodes, edges and relationship statements (or None)."""
    cypher = TEMPLATES[(intent, query_id)]["subgraph"]
    if cypher is None:
        return None
    nodes, edges = {}, {}
    for record in session.run(cypher, build_params(entities)):
        for value in record.values():
            for path in value if isinstance(value, list) else [value]:
                if not isinstance(path, Path):
                    continue
                for node in path.nodes:
                    label, name = node_name(node)
                    nodes[node.element_id] = {"id": node.element_id, "label": label, "name": name}
                for rel in path.relationships:
                    edges[rel.element_id] = {"from": rel.start_node.element_id, "type": rel.type,
                                             "to": rel.end_node.element_id}
    patterns = sorted({f"({nodes[e['from']]['label']})-[:{e['type']}]->({nodes[e['to']]['label']})"
                       for e in edges.values()})
    statements = [f"({nodes[e['from']]['name']})-[:{e['type']}]->({nodes[e['to']]['name']})" for e in edges.values()]
    return {"cypher": cypher, "nodes": list(nodes.values()), "edges": list(edges.values()),
            "patterns": patterns, "statements": statements}
