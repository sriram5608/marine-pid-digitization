"""
graph_import.py
---------------
Imports component maps (JSON) into Neo4j graph database.
Each component becomes a Node; connections between them become Edges.

Prerequisites:
    pip install neo4j
    Neo4j Community Edition running locally (default: bolt://localhost:7687)

Usage:
    python scripts/graph_import.py --file data/exports/component_maps/hfo_system_components.json
    python scripts/graph_import.py --all     # Import all component maps
"""

import argparse
import json
from pathlib import Path


# ── Configuration ──────────────────────────────────────────────────────────────
NEO4J_URI      = "bolt://localhost:7687"
NEO4J_USER     = "neo4j"
NEO4J_PASSWORD = "password"          # Change to your Neo4j password
COMPONENT_DIR  = "data/exports/component_maps"
# ───────────────────────────────────────────────────────────────────────────────


def create_node(tx, component: dict):
    """Create a component node in Neo4j."""
    query = """
    MERGE (c:Component {id: $id})
    SET c.type        = $type,
        c.tags        = $tags,
        c.page_coords = $page_coords,
        c.source_page = $source_page,
        c.drawing_ref = $drawing_ref
    """
    tx.run(query,
        id          = component["id"],
        type        = component["type"],
        tags        = component.get("tags", []),
        page_coords = component.get("page_coords", []),
        source_page = component.get("source_page", ""),
        drawing_ref = component.get("drawing_ref", ""),
    )


def import_components(driver, components: list[dict]):
    """Import a list of components as nodes into Neo4j."""
    with driver.session() as session:
        for component in components:
            session.execute_write(create_node, component)
    print(f"  Imported {len(components)} nodes.")


def main():
    parser = argparse.ArgumentParser(description="Import P&ID component maps into Neo4j.")
    parser.add_argument("--file", help="Path to a single component map JSON file")
    parser.add_argument("--all",  action="store_true", help="Import all JSON files in component_maps/")
    args = parser.parse_args()

    try:
        from neo4j import GraphDatabase
    except ImportError:
        print("neo4j driver not installed. Run: pip install neo4j")
        return

    project_root = Path(__file__).parent.parent

    # Collect files to import
    if args.all:
        files = list((project_root / COMPONENT_DIR).glob("*.json"))
    elif args.file:
        files = [Path(args.file)]
    else:
        print("Provide --file or --all.")
        return

    if not files:
        print("No JSON files found. Run ocr_extract.py first.")
        return

    print(f"Connecting to Neo4j at {NEO4J_URI}...")
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    try:
        driver.verify_connectivity()
        print("Connected.\n")
    except Exception as e:
        print(f"Could not connect to Neo4j: {e}")
        print("Make sure Neo4j is running. Download: https://neo4j.com/download/")
        return

    for json_file in files:
        print(f"Importing {json_file.name}...")
        with open(json_file) as f:
            components = json.load(f)
        import_components(driver, components)

    driver.close()
    print("\nImport complete.")
    print("\nExample queries to run in Neo4j Browser:")
    print('  MATCH (c:Component) RETURN c LIMIT 25')
    print('  MATCH (c:Component {type: "Pump_Centrifugal"}) RETURN c')


if __name__ == "__main__":
    main()
