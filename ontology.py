"""
SiC Digital Twin — Process Ontology
=====================================
Graph-based process ontology with ProcessNode, ProcessEdge,
and ProcessOntology for the Petrol-C → SiC MOSFET value chain.

Enables flexible module interconnection, data flow tracking,
and scenario analysis.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Any


class NodeType(Enum):
    FEEDSTOCK = "feedstock"
    PROCESS = "process"
    INTERMEDIATE = "intermediate"
    PRODUCT = "product"
    UTILITY = "utility"
    WASTE = "waste"


class EdgeType(Enum):
    MATERIAL_FLOW = "material_flow"
    ENERGY_FLOW = "energy_flow"
    INFORMATION = "information"


@dataclass
class ProcessNode:
    """Represents any entity in the SiC value chain."""
    id: str
    name: str
    node_type: NodeType
    module: Optional[str] = None  # e.g., "M1", "M2", ...
    properties: Dict[str, Any] = field(default_factory=dict)
    description: str = ""

    def __hash__(self):
        return hash(self.id)


@dataclass
class ProcessEdge:
    """Connects two ProcessNodes with typed relationship."""
    source_id: str
    target_id: str
    edge_type: EdgeType
    properties: Dict[str, Any] = field(default_factory=dict)
    label: str = ""


class ProcessOntology:
    """
    Directed graph of ProcessNodes and ProcessEdges.
    Provides traversal, pipeline execution, and data flow tracking.
    """

    def __init__(self):
        self.nodes: Dict[str, ProcessNode] = {}
        self.edges: List[ProcessEdge] = []

    def add_node(self, node: ProcessNode) -> None:
        self.nodes[node.id] = node

    def add_edge(self, edge: ProcessEdge) -> None:
        if edge.source_id not in self.nodes:
            raise ValueError(f"Source node '{edge.source_id}' not found")
        if edge.target_id not in self.nodes:
            raise ValueError(f"Target node '{edge.target_id}' not found")
        self.edges.append(edge)

    def get_node(self, node_id: str) -> Optional[ProcessNode]:
        return self.nodes.get(node_id)

    def get_downstream(self, node_id: str, edge_type: Optional[EdgeType] = None) -> List[ProcessNode]:
        """Get all downstream nodes from a given node."""
        result = []
        for edge in self.edges:
            if edge.source_id == node_id:
                if edge_type is None or edge.edge_type == edge_type:
                    node = self.nodes.get(edge.target_id)
                    if node:
                        result.append(node)
        return result

    def get_upstream(self, node_id: str, edge_type: Optional[EdgeType] = None) -> List[ProcessNode]:
        """Get all upstream nodes from a given node."""
        result = []
        for edge in self.edges:
            if edge.target_id == node_id:
                if edge_type is None or edge.edge_type == edge_type:
                    node = self.nodes.get(edge.source_id)
                    if node:
                        result.append(node)
        return result

    def get_edges_from(self, node_id: str) -> List[ProcessEdge]:
        return [e for e in self.edges if e.source_id == node_id]

    def get_edges_to(self, node_id: str) -> List[ProcessEdge]:
        return [e for e in self.edges if e.target_id == node_id]

    def get_process_chain(self) -> List[ProcessNode]:
        """Return ordered list of PROCESS nodes via topological sort."""
        process_nodes = {nid: n for nid, n in self.nodes.items()
                         if n.node_type == NodeType.PROCESS}
        material_edges = [e for e in self.edges
                          if e.edge_type == EdgeType.MATERIAL_FLOW
                          and e.source_id in process_nodes
                          and e.target_id in process_nodes]

        # Simple topological sort (Kahn's algorithm)
        in_degree = {nid: 0 for nid in process_nodes}
        adj = {nid: [] for nid in process_nodes}
        for edge in material_edges:
            adj[edge.source_id].append(edge.target_id)
            in_degree[edge.target_id] += 1

        queue = [nid for nid, deg in in_degree.items() if deg == 0]
        sorted_nodes = []
        while queue:
            nid = queue.pop(0)
            sorted_nodes.append(process_nodes[nid])
            for downstream_id in adj[nid]:
                in_degree[downstream_id] -= 1
                if in_degree[downstream_id] == 0:
                    queue.append(downstream_id)

        return sorted_nodes

    def get_material_flow_path(self) -> List[str]:
        """Return ordered list of node IDs in the material flow."""
        chain = self.get_process_chain()
        return [n.id for n in chain]

    def to_dict(self) -> Dict:
        """Serialize ontology for visualization."""
        return {
            "nodes": [
                {
                    "id": n.id,
                    "name": n.name,
                    "type": n.node_type.value,
                    "module": n.module,
                    "description": n.description,
                }
                for n in self.nodes.values()
            ],
            "edges": [
                {
                    "source": e.source_id,
                    "target": e.target_id,
                    "type": e.edge_type.value,
                    "label": e.label,
                }
                for e in self.edges
            ],
        }


def build_default_ontology() -> ProcessOntology:
    """
    Build the canonical Petrol-C → SiC MOSFET ontology.

    PetCoke →(M2)→ Acid Leach →(M3)→ Halogen Purify →(M4)→ Thermal
    →(M5)→ Acheson →(M6)→ Sublimation →(M7)→ PVT →(M8)→ Wafering/CMP
    with M1 (Feedstock), M9 (Device), M10 (LCA/Econ) as analysis nodes.
    """
    onto = ProcessOntology()

    # ----- FEEDSTOCK NODES -----
    onto.add_node(ProcessNode(
        id="petcoke", name="Petroleum Coke",
        node_type=NodeType.FEEDSTOCK, module="M1",
        description="Raw carbon feedstock (green/calcined/needle coke)"
    ))
    onto.add_node(ProcessNode(
        id="silica", name="Silica Sand (SiO₂)",
        node_type=NodeType.FEEDSTOCK,
        description="High-purity quartz sand for Acheson process"
    ))

    # ----- PROCESS NODES (M2–M8) -----
    onto.add_node(ProcessNode(
        id="acid_leach", name="Acid Leaching",
        node_type=NodeType.PROCESS, module="M2",
        description="Shrinking core model: Fe, Al, Ca, V, Ni removal"
    ))
    onto.add_node(ProcessNode(
        id="halogen_purify", name="Halogen Purification",
        node_type=NodeType.PROCESS, module="M3",
        description="Cl₂/HCl at 1500–2000°C: deep impurity removal"
    ))
    onto.add_node(ProcessNode(
        id="thermal_treat", name="Thermal Treatment",
        node_type=NodeType.PROCESS, module="M4",
        description="Pyrolysis + Avrami crystallization at 1400°C"
    ))
    onto.add_node(ProcessNode(
        id="acheson", name="Acheson Synthesis",
        node_type=NodeType.PROCESS, module="M5",
        description="SiO₂+3C→SiC+2CO at 1800–2700°C"
    ))
    onto.add_node(ProcessNode(
        id="sublimation", name="Sublimation Purification",
        node_type=NodeType.PROCESS, module="M6",
        description="Hertz–Knudsen + BPS: 5N+ purity"
    ))
    onto.add_node(ProcessNode(
        id="pvt_growth", name="PVT Crystal Growth",
        node_type=NodeType.PROCESS, module="M7",
        description="4H-SiC boule growth via physical vapor transport"
    ))
    onto.add_node(ProcessNode(
        id="wafering", name="Wafering & CMP",
        node_type=NodeType.PROCESS, module="M8",
        description="Wire saw + Preston equation CMP"
    ))

    # ----- INTERMEDIATE NODES -----
    onto.add_node(ProcessNode(
        id="leached_carbon", name="Leached Carbon",
        node_type=NodeType.INTERMEDIATE,
        description="~500 ppm total impurity after acid treatment"
    ))
    onto.add_node(ProcessNode(
        id="purified_carbon", name="Purified Carbon",
        node_type=NodeType.INTERMEDIATE,
        description="~10–20 ppm after halogen treatment"
    ))
    onto.add_node(ProcessNode(
        id="thermal_carbon", name="Thermally Treated Carbon",
        node_type=NodeType.INTERMEDIATE,
        description="Volatiles removed, crystallinity ~85%"
    ))
    onto.add_node(ProcessNode(
        id="sic_powder", name="SiC Powder",
        node_type=NodeType.INTERMEDIATE,
        description="Acheson-grade SiC, 3N–4N purity"
    ))
    onto.add_node(ProcessNode(
        id="sic_purified", name="Purified SiC",
        node_type=NodeType.INTERMEDIATE,
        description="5N+ sublimation-purified SiC"
    ))
    onto.add_node(ProcessNode(
        id="sic_boule", name="4H-SiC Boule",
        node_type=NodeType.INTERMEDIATE,
        description="Single crystal boule from PVT"
    ))

    # ----- PRODUCT NODES -----
    onto.add_node(ProcessNode(
        id="sic_wafer", name="SiC Wafer",
        node_type=NodeType.PRODUCT, module="M8",
        description="Epi-ready 150/200mm 4H-SiC wafer"
    ))
    onto.add_node(ProcessNode(
        id="sic_mosfet", name="SiC MOSFET",
        node_type=NodeType.PRODUCT, module="M9",
        description="SiC power MOSFET device"
    ))

    # ----- UTILITY NODES -----
    onto.add_node(ProcessNode(
        id="electricity", name="Electricity",
        node_type=NodeType.UTILITY,
        description="Grid or solar power supply"
    ))
    onto.add_node(ProcessNode(
        id="water", name="Process Water",
        node_type=NodeType.UTILITY,
        description="DI water, cooling, CMP slurry"
    ))

    # ----- WASTE NODES -----
    onto.add_node(ProcessNode(
        id="co_gas", name="CO Gas",
        node_type=NodeType.WASTE,
        description="From Acheson: SiO₂+3C→SiC+2CO"
    ))
    onto.add_node(ProcessNode(
        id="spent_acid", name="Spent Acid",
        node_type=NodeType.WASTE,
        description="Metal-laden acid waste"
    ))
    onto.add_node(ProcessNode(
        id="kerf_loss", name="Kerf Loss",
        node_type=NodeType.WASTE,
        description="SiC material lost during wire sawing"
    ))

    # ===== MATERIAL FLOW EDGES =====
    # Main chain: Feedstock → Process → Intermediate → Process → ...
    material_chain = [
        ("petcoke",         "acid_leach",      "Petro coke input"),
        ("acid_leach",      "leached_carbon",  "~500 ppm"),
        ("leached_carbon",  "halogen_purify",  "To halogen stage"),
        ("halogen_purify",  "purified_carbon", "~10–20 ppm"),
        ("purified_carbon", "thermal_treat",   "To thermal stage"),
        ("thermal_treat",   "thermal_carbon",  "Crystallized carbon"),
        ("thermal_carbon",  "acheson",         "Carbon input"),
        ("silica",          "acheson",         "SiO₂ input"),
        ("acheson",         "sic_powder",      "SiC powder output"),
        ("sic_powder",      "sublimation",     "To sublimation"),
        ("sublimation",     "sic_purified",    "5N+ SiC"),
        ("sic_purified",    "pvt_growth",      "Source material"),
        ("pvt_growth",      "sic_boule",       "4H-SiC boule"),
        ("sic_boule",       "wafering",        "To wafering"),
        ("wafering",        "sic_wafer",       "Epi-ready wafer"),
    ]
    for src, tgt, label in material_chain:
        onto.add_edge(ProcessEdge(src, tgt, EdgeType.MATERIAL_FLOW, label=label))

    # Waste flows
    onto.add_edge(ProcessEdge("acheson", "co_gas", EdgeType.MATERIAL_FLOW, label="2CO per SiC"))
    onto.add_edge(ProcessEdge("acid_leach", "spent_acid", EdgeType.MATERIAL_FLOW, label="Metal-laden waste"))
    onto.add_edge(ProcessEdge("wafering", "kerf_loss", EdgeType.MATERIAL_FLOW, label="~30% kerf loss"))

    # ===== ENERGY FLOW EDGES =====
    process_nodes = ["acid_leach", "halogen_purify", "thermal_treat",
                     "acheson", "sublimation", "pvt_growth", "wafering"]
    for pnode in process_nodes:
        onto.add_edge(ProcessEdge(
            "electricity", pnode, EdgeType.ENERGY_FLOW,
            label=f"Power to {pnode}"
        ))

    onto.add_edge(ProcessEdge("water", "acid_leach", EdgeType.MATERIAL_FLOW, label="Process water"))
    onto.add_edge(ProcessEdge("water", "wafering", EdgeType.MATERIAL_FLOW, label="CMP water"))

    return onto
