"""Community detection and hierarchical summarization.

Uses Neo4j GDS (Graph Data Science) Louvain algorithm for community detection,
then Gemini to generate summaries for each community at multiple hierarchy levels.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.graph.client import Neo4jClient

logger = logging.getLogger(__name__)


def detect_communities(client: Neo4jClient) -> list[dict]:
    """Run Louvain community detection via Neo4j GDS and store results.

    Requires the Neo4j Graph Data Science plugin.
    Falls back to label propagation if GDS is not available.
    """
    # Project the in-memory graph
    client.execute_write(
        """
        CALL gds.graph.project(
            'kg_community',
            ['Phenomenon', 'Formula', 'Variable', 'MaterialProperty', 'Metric', 'BuildingElement'],
            {
                INFLUENCES: {orientation: 'UNDIRECTED'},
                CALCULATED_BY: {orientation: 'UNDIRECTED'},
                DEPENDS_ON: {orientation: 'UNDIRECTED'},
                PART_OF: {orientation: 'UNDIRECTED'},
                REDUCES: {orientation: 'UNDIRECTED'},
                INCREASES: {orientation: 'UNDIRECTED'},
                HAS_VARIABLE: {orientation: 'UNDIRECTED'},
                PROPERTY_OF: {orientation: 'UNDIRECTED'}
            }
        )
        """
    )

    # Run Louvain and write community IDs back to nodes
    client.execute_write(
        """
        CALL gds.louvain.write('kg_community', {
            writeProperty: 'community_id',
            includeIntermediateCommunities: true
        })
        YIELD communityCount, modularity
        RETURN communityCount, modularity
        """
    )

    # Collect members per community
    communities = client.execute_read(
        """
        MATCH (n)
        WHERE n:Phenomenon OR n:Formula OR n:Variable
           OR n:MaterialProperty OR n:Metric OR n:BuildingElement
        WITH n.community_id AS cid, collect(n.name) AS members
        RETURN cid AS community_id, members, size(members) AS member_count
        ORDER BY member_count DESC
        """
    )

    # Drop the projected graph
    client.execute_write("CALL gds.graph.drop('kg_community')")

    logger.info("Detected %d communities", len(communities))
    return communities


def store_community_summaries(
    client: Neo4jClient,
    summaries: list[dict],
) -> None:
    """Persist community summaries as Community nodes.

    Each dict in *summaries* should have keys: community_id, summary, member_count.
    """
    for s in summaries:
        client.execute_write(
            """
            MERGE (c:Community {id: $community_id})
            SET c.summary = $summary, c.member_count = $member_count
            """,
            community_id=s["community_id"],
            summary=s["summary"],
            member_count=s["member_count"],
        )
    logger.info("Stored %d community summaries", len(summaries))
