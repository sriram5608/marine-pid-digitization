// ─────────────────────────────────────────────────────────────────────────────
// Neo4j Cypher Queries for Marine P&ID Digital Twin
// Run in Neo4j Browser: http://localhost:7474
// ─────────────────────────────────────────────────────────────────────────────


// ── Exploration ───────────────────────────────────────────────────────────────

// View all components (limit 25)
MATCH (c:Component) RETURN c LIMIT 25;

// Count components by type
MATCH (c:Component)
RETURN c.type AS type, count(*) AS count
ORDER BY count DESC;

// Find all pumps
MATCH (c:Component)
WHERE c.type STARTS WITH "Pump"
RETURN c;

// Find a component by tag (e.g., valve tag "F001V")
MATCH (c:Component)
WHERE "F001V" IN c.tags
RETURN c;


// ── Pathfinding ───────────────────────────────────────────────────────────────

// Shortest line-up path between two tanks
MATCH p = shortestPath(
  (a:Component {id: "TANK_HFO_BUNKER_1"})-[*]-(b:Component {id: "TANK_HFO_SETTLING"})
)
RETURN p;

// List all valves on the shortest path (line-up procedure)
MATCH p = shortestPath(
  (a:Component {id: "TANK_HFO_BUNKER_1"})-[*]-(b:Component {id: "TANK_HFO_SETTLING"})
)
UNWIND nodes(p) AS n
WHERE n.type ENDS WITH "_Valve"
RETURN n.id AS valve, n.tags AS tag, n.type AS type;


// ── Redundancy / Pump Failure ─────────────────────────────────────────────────

// Find alternative path that avoids a specific pump
MATCH p = shortestPath(
  (a:Component {id: "TANK_HFO_BUNKER_1"})-[*]-(b:Component {id: "TANK_HFO_SETTLING"})
)
WHERE NONE(n IN nodes(p) WHERE n.id = "Pump_Centrifugal_0023")
RETURN p;

// Find all pumps that serve the same source/destination (redundancy map)
MATCH (a:Component)-[:CONNECTED_TO]->(pump:Component)-[:CONNECTED_TO]->(b:Component)
WHERE pump.type STARTS WITH "Pump"
RETURN a.id AS upstream, pump.id AS pump, b.id AS downstream;
