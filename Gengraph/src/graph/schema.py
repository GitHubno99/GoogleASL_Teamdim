"""Neo4j schema definitions for the building energy knowledge graph."""

from __future__ import annotations

from enum import Enum


class NodeLabel(str, Enum):
    """Knowledge graph node types."""

    PHENOMENON = "Phenomenon"
    FORMULA = "Formula"
    VARIABLE = "Variable"
    MATERIAL_PROPERTY = "MaterialProperty"
    METRIC = "Metric"
    BUILDING_ELEMENT = "BuildingElement"


ALL_NODE_LABELS = [label.value for label in NodeLabel]


class RelationType(str, Enum):
    """Knowledge graph relationship types."""

    INFLUENCES = "INFLUENCES"
    CALCULATED_BY = "CALCULATED_BY"
    DEPENDS_ON = "DEPENDS_ON"
    PART_OF = "PART_OF"
    REDUCES = "REDUCES"
    INCREASES = "INCREASES"
    HAS_VARIABLE = "HAS_VARIABLE"
    PROPERTY_OF = "PROPERTY_OF"


# Cypher statements to initialize the schema constraints
SCHEMA_INIT_CYPHER = [
    "CREATE CONSTRAINT IF NOT EXISTS FOR (n:Phenomenon) REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT IF NOT EXISTS FOR (n:Formula) REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT IF NOT EXISTS FOR (n:Variable) REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT IF NOT EXISTS FOR (n:MaterialProperty) REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT IF NOT EXISTS FOR (n:Metric) REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT IF NOT EXISTS FOR (n:BuildingElement) REQUIRE n.name IS UNIQUE",
]

# Per-label vector indexes (one per node type, no KGNode needed)
VECTOR_INDEX_CYPHERS = [
    f"""
    CREATE VECTOR INDEX vec_{label.lower()} IF NOT EXISTS
    FOR (n:{label})
    ON (n.embedding)
    OPTIONS {{indexConfig: {{
        `vector.dimensions`: $dimension,
        `vector.similarity_function`: 'cosine'
    }}}}
    """
    for label in ALL_NODE_LABELS
]


def get_schema_for_domain(domain_config) -> tuple[list[str], list[str], list[str]]:
    """Generate schema DDL for a domain.

    Returns (constraints, vector_indexes, all_labels).
    """
    labels = domain_config.node_labels
    constraints = [
        f"CREATE CONSTRAINT IF NOT EXISTS FOR (n:{label}) REQUIRE n.name IS UNIQUE"
        for label in labels
    ]
    vector_indexes = [
        f"""
        CREATE VECTOR INDEX vec_{label.lower()} IF NOT EXISTS
        FOR (n:{label})
        ON (n.embedding)
        OPTIONS {{indexConfig: {{
            `vector.dimensions`: $dimension,
            `vector.similarity_function`: 'cosine'
        }}}}
        """
        for label in labels
    ]
    return constraints, vector_indexes, labels
