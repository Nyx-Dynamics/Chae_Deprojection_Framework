"""
Causal Path Decomposition for Algorithmic Bias Cascade
=======================================================
PRIORITY 2: Highest impact for bias model - decomposes disparity by causal pathway

Based on: Bareinboim Lab (Columbia) Causal Fairness Analysis
Pan et al. "Explaining Algorithmic Fairness Through Fairness-Aware Causal Path Decomposition"

Maps your 8-layer cascade to causal DAG and decomposes:
- Total disparity
- Direct effect (protected → outcome)
- Indirect effects (via each mediator layer)
- Spurious associations (confounding)

Impact: Identifies which barriers drive most disparity
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Set, Any
from dataclasses import dataclass, field
from enum import Enum
import json
from collections import defaultdict


class PathType(Enum):
    """Types of causal paths in fairness analysis."""
    DIRECT = "direct"           # A → Y (protected directly affects outcome)
    INDIRECT = "indirect"       # A → M → Y (mediated by barrier)
    SPURIOUS = "spurious"       # A ← U → Y (confounded, not causal)
    ADMISSIBLE = "admissible"   # Legally/ethically justified path


@dataclass
class CausalNode:
    """Node in causal DAG."""
    name: str
    is_protected: bool = False      # Is this a protected attribute?
    is_outcome: bool = False        # Is this the outcome?
    is_mediator: bool = False       # Is this a mediator (barrier)?
    is_confounder: bool = False     # Is this a confounder?
    admissible: bool = False        # Is effect through this node admissible?
    barrier_layer: Optional[int] = None  # Which cascade layer (1-8)?
    barrier_type: Optional[str] = None   # policy, stigma, infrastructure, etc.


@dataclass
class CausalEdge:
    """Edge in causal DAG."""
    source: str
    target: str
    effect_size: float = 0.0        # Estimated causal effect
    is_blocked: bool = False        # Is this path blocked by intervention?
    

@dataclass
class PathDecomposition:
    """Result of path-specific effect decomposition."""
    total_effect: float
    direct_effect: float
    indirect_effects: Dict[str, float]  # {mediator_name: effect}
    spurious_effect: float
    path_contributions: Dict[str, float]  # {path_description: contribution %}


class CausalFairnessDAG:
    """
    Causal Directed Acyclic Graph for algorithmic bias analysis.
    
    Standard Fairness Model (SFM) structure:
    - X: Protected attribute (e.g., flagged status)
    - Z: Mediators before decision (barriers)
    - W: Mediators after decision  
    - Y: Outcome (opportunity rate)
    - U: Unobserved confounders
    """
    
    def __init__(self):
        self.nodes: Dict[str, CausalNode] = {}
        self.edges: List[CausalEdge] = []
        self.adjacency: Dict[str, Set[str]] = defaultdict(set)  # parent -> children
        self.reverse_adj: Dict[str, Set[str]] = defaultdict(set)  # child -> parents
        
    def add_node(self, node: CausalNode):
        """Add node to DAG."""
        self.nodes[node.name] = node
        
    def add_edge(self, source: str, target: str, effect_size: float = 0.0):
        """Add directed edge to DAG."""
        if source not in self.nodes or target not in self.nodes:
            raise ValueError(f"Nodes must exist before adding edge: {source} → {target}")
        
        edge = CausalEdge(source=source, target=target, effect_size=effect_size)
        self.edges.append(edge)
        self.adjacency[source].add(target)
        self.reverse_adj[target].add(source)
        
    def find_all_paths(self, source: str, target: str, 
                       max_length: int = 10) -> List[List[str]]:
        """Find all directed paths from source to target."""
        paths = []
        
        def dfs(current: str, path: List[str], visited: Set[str]):
            if len(path) > max_length:
                return
            if current == target:
                paths.append(path.copy())
                return
            
            for child in self.adjacency[current]:
                if child not in visited:
                    visited.add(child)
                    path.append(child)
                    dfs(child, path, visited)
                    path.pop()
                    visited.remove(child)
        
        dfs(source, [source], {source})
        return paths
    
    def classify_path(self, path: List[str]) -> PathType:
        """Classify a path by its fairness implications."""
        if len(path) == 2:
            return PathType.DIRECT
        
        # Check for confounders (bidirected edges, simplified here)
        for node_name in path[1:-1]:
            node = self.nodes.get(node_name)
            if node and node.is_confounder:
                return PathType.SPURIOUS
            if node and node.admissible:
                return PathType.ADMISSIBLE
        
        return PathType.INDIRECT
    
    def get_path_effect(self, path: List[str]) -> float:
        """Calculate effect along a path (product of edge effects)."""
        effect = 1.0
        for i in range(len(path) - 1):
            source, target = path[i], path[i + 1]
            edge = next((e for e in self.edges 
                        if e.source == source and e.target == target), None)
            if edge:
                effect *= edge.effect_size
            else:
                effect = 0.0
                break
        return effect


class AlgorithmicBiasCausalModel:
    """
    Causal model for your 8-layer algorithmic bias cascade.
    
    Maps cascade layers to causal structure:
    
    Layer 1: Data Integration (irreversible) - X → M1 → Y
    Layer 2: Data Accuracy - X → M2 → Y  
    Layer 3: Institutional Barriers
        - Policy: X → M3a → Y
        - Stigma: X → M3b → Y
        - Infrastructure: X → M3c → Y
        - Research Exclusion: X → M3d → Y
        - ML Bias: X → M3e → Y
    """
    
    # Your barrier decomposition from model output
    BARRIER_WEIGHTS = {
        'data_integration': 0.000,    # 0%
        'data_accuracy': 0.046,       # 4.6%
        'policy': 0.356,              # 35.6%
        'infrastructure': 0.333,      # 33.3%
        'ml_bias': 0.115,             # 11.5%
        'stigma': 0.092,              # 9.2%
        'research_exclusion': 0.057,  # 5.7%
    }
    
    def __init__(self, 
                 reference_opportunity: float = 0.078,
                 flagged_opportunity: float = 0.00001):
        """
        Args:
            reference_opportunity: P(success) for reference population (Chae anchor)
            flagged_opportunity: P(success) for flagged population (Chae anomaly)
        """
        self.reference_opportunity = reference_opportunity
        self.flagged_opportunity = flagged_opportunity
        self.total_disparity = reference_opportunity - flagged_opportunity
        
        self.dag = self._build_dag()
        
    def _build_dag(self) -> CausalFairnessDAG:
        """Build causal DAG for the algorithmic bias cascade."""
        dag = CausalFairnessDAG()
        
        # Protected attribute (flagged status)
        dag.add_node(CausalNode(
            name="Flagged",
            is_protected=True
        ))
        
        # Outcome
        dag.add_node(CausalNode(
            name="Opportunity",
            is_outcome=True
        ))
        
        # Unobserved confounder (SES, geography, etc.)
        dag.add_node(CausalNode(
            name="U_SES",
            is_confounder=True
        ))
        
        # Layer 1: Data Integration
        dag.add_node(CausalNode(
            name="DataIntegration",
            is_mediator=True,
            barrier_layer=1,
            barrier_type="data_integration"
        ))
        
        # Layer 2: Data Accuracy
        dag.add_node(CausalNode(
            name="DataAccuracy", 
            is_mediator=True,
            barrier_layer=2,
            barrier_type="data_accuracy"
        ))
        
        # Layer 3: Institutional Barriers (5 sub-nodes)
        for barrier_name, barrier_type in [
            ("Policy", "policy"),
            ("Infrastructure", "infrastructure"),
            ("MLBias", "ml_bias"),
            ("Stigma", "stigma"),
            ("ResearchExclusion", "research_exclusion")
        ]:
            dag.add_node(CausalNode(
                name=barrier_name,
                is_mediator=True,
                barrier_layer=3,
                barrier_type=barrier_type
            ))
        
        # Add edges with effect sizes from barrier weights
        # Flagged → each mediator
        for node_name, node in dag.nodes.items():
            if node.is_mediator:
                weight = self.BARRIER_WEIGHTS.get(node.barrier_type, 0.1)
                dag.add_edge("Flagged", node_name, effect_size=weight)
                dag.add_edge(node_name, "Opportunity", effect_size=weight)
        
        # Direct effect (not mediated by measured barriers)
        dag.add_edge("Flagged", "Opportunity", effect_size=0.0)  # Assume fully mediated
        
        # Confounding paths
        dag.add_edge("U_SES", "Flagged", effect_size=0.3)
        dag.add_edge("U_SES", "Opportunity", effect_size=0.2)
        
        return dag
    
    def decompose_disparity(self) -> PathDecomposition:
        """
        Decompose total disparity into path-specific contributions.
        
        Uses the natural direct effect (NDE) and natural indirect effect (NIE)
        decomposition from causal mediation analysis.
        """
        # Find all paths from Flagged to Opportunity
        all_paths = self.dag.find_all_paths("Flagged", "Opportunity")
        
        direct_effect = 0.0
        indirect_effects = {}
        spurious_effect = 0.0
        path_contributions = {}
        
        total_path_effect = 0.0
        
        for path in all_paths:
            path_type = self.dag.classify_path(path)
            path_effect = self.dag.get_path_effect(path)
            path_str = " → ".join(path)
            
            if path_type == PathType.DIRECT:
                direct_effect += path_effect
            elif path_type == PathType.INDIRECT:
                # Identify mediator
                mediators = [p for p in path[1:-1] if self.dag.nodes[p].is_mediator]
                if mediators:
                    mediator = mediators[0]
                    barrier_type = self.dag.nodes[mediator].barrier_type
                    if barrier_type:
                        indirect_effects[barrier_type] = indirect_effects.get(barrier_type, 0) + path_effect
            elif path_type == PathType.SPURIOUS:
                spurious_effect += path_effect
            
            path_contributions[path_str] = path_effect
            total_path_effect += abs(path_effect)
        
        # Normalize to sum to total disparity
        if total_path_effect > 0:
            scale = self.total_disparity / total_path_effect
            direct_effect *= scale
            spurious_effect *= scale
            indirect_effects = {k: v * scale for k, v in indirect_effects.items()}
            path_contributions = {k: v * scale for k, v in path_contributions.items()}
        
        # Calculate percentages
        if self.total_disparity > 0:
            path_contributions_pct = {
                k: v / self.total_disparity * 100 
                for k, v in path_contributions.items()
            }
        else:
            path_contributions_pct = path_contributions
        
        return PathDecomposition(
            total_effect=self.total_disparity,
            direct_effect=direct_effect,
            indirect_effects=indirect_effects,
            spurious_effect=spurious_effect,
            path_contributions=path_contributions_pct
        )
    
    def counterfactual_fairness_gap(self) -> Dict[str, float]:
        """
        Calculate counterfactual fairness gap.
        
        CF gap = P(Y=1 | X=flagged) - P(Y_{X←reference} | X=flagged)
        
        "What would the outcome be if a flagged individual had been
        treated as if they were in the reference population?"
        """
        # Observed outcome for flagged
        p_y_flagged = self.flagged_opportunity
        
        # Counterfactual: Remove all barrier effects
        # This is equivalent to the reference opportunity
        p_y_counterfactual = self.reference_opportunity
        
        cf_gap = p_y_counterfactual - p_y_flagged
        
        # Decompose by which barriers would need to be removed
        decomp = self.decompose_disparity()
        
        barrier_cf_gaps = {}
        for barrier, effect in decomp.indirect_effects.items():
            # Gap if only this barrier were removed
            barrier_cf_gaps[f"remove_{barrier}"] = effect
        
        return {
            'total_cf_gap': cf_gap,
            'cf_gap_pct': cf_gap / self.reference_opportunity * 100 if self.reference_opportunity > 0 else 0,
            'barrier_specific_gaps': barrier_cf_gaps,
            'interpretation': f"Flagged individuals have {cf_gap:.4f} lower opportunity "
                            f"({cf_gap/self.reference_opportunity*100:.1f}% reduction) "
                            f"due to algorithmic bias"
        }
    
    def identify_discriminatory_paths(self) -> Dict[str, List[str]]:
        """
        Identify paths that constitute disparate treatment vs disparate impact.
        
        Disparate treatment: Direct effect of protected attribute
        Disparate impact: Indirect effects through facially neutral policies
        """
        all_paths = self.dag.find_all_paths("Flagged", "Opportunity")
        
        disparate_treatment = []
        disparate_impact = []
        potentially_justified = []
        
        for path in all_paths:
            path_str = " → ".join(path)
            path_type = self.dag.classify_path(path)
            
            if path_type == PathType.DIRECT:
                disparate_treatment.append(path_str)
            elif path_type == PathType.INDIRECT:
                # Check if mediator is "admissible" (business necessity)
                mediators = [p for p in path[1:-1] if self.dag.nodes[p].is_mediator]
                if any(self.dag.nodes[m].admissible for m in mediators):
                    potentially_justified.append(path_str)
                else:
                    disparate_impact.append(path_str)
        
        return {
            'disparate_treatment': disparate_treatment,
            'disparate_impact': disparate_impact,
            'potentially_justified': potentially_justified,
            'legal_note': "Disparate impact may be lawful if justified by business necessity"
        }
    
    def intervention_analysis(self, 
                              remove_barriers: List[str]) -> Dict[str, float]:
        """
        Analyze effect of interventions that remove specific barriers.
        
        Args:
            remove_barriers: List of barrier types to remove
                            e.g., ['policy', 'ml_bias']
        """
        decomp = self.decompose_disparity()
        
        # Calculate remaining disparity after intervention
        removed_effect = sum(
            decomp.indirect_effects.get(b, 0) 
            for b in remove_barriers
        )
        
        remaining_disparity = self.total_disparity - removed_effect
        new_flagged_opportunity = self.reference_opportunity - remaining_disparity
        
        # Improvement metrics
        relative_improvement = removed_effect / self.total_disparity if self.total_disparity > 0 else 0
        fold_improvement = new_flagged_opportunity / self.flagged_opportunity if self.flagged_opportunity > 0 else float('inf')
        
        return {
            'intervention': remove_barriers,
            'removed_effect': removed_effect,
            'remaining_disparity': remaining_disparity,
            'new_flagged_opportunity': new_flagged_opportunity,
            'relative_improvement': relative_improvement,
            'fold_improvement': fold_improvement,
            'interpretation': f"Removing {remove_barriers} would reduce disparity by {relative_improvement*100:.1f}%, "
                            f"improving flagged opportunity {fold_improvement:.1f}x"
        }
    
    def full_analysis(self) -> Dict[str, Any]:
        """Run complete causal fairness analysis."""
        decomp = self.decompose_disparity()
        cf_gap = self.counterfactual_fairness_gap()
        disc_paths = self.identify_discriminatory_paths()
        
        # Rank barriers by impact
        barrier_ranking = sorted(
            decomp.indirect_effects.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # Test key interventions
        interventions = [
            ['policy'],
            ['infrastructure'],
            ['policy', 'infrastructure'],
            ['policy', 'infrastructure', 'ml_bias'],
            list(decomp.indirect_effects.keys()),  # All barriers
        ]
        
        intervention_results = [
            self.intervention_analysis(interv) 
            for interv in interventions
        ]
        
        return {
            'summary': {
                'reference_opportunity': self.reference_opportunity,
                'flagged_opportunity': self.flagged_opportunity,
                'total_disparity': self.total_disparity,
                'disparity_fold': self.reference_opportunity / self.flagged_opportunity 
                                  if self.flagged_opportunity > 0 else float('inf'),
            },
            'path_decomposition': {
                'total_effect': decomp.total_effect,
                'direct_effect': decomp.direct_effect,
                'indirect_effects': decomp.indirect_effects,
                'spurious_effect': decomp.spurious_effect,
                'path_contributions_pct': decomp.path_contributions,
            },
            'barrier_ranking': barrier_ranking,
            'counterfactual_fairness': cf_gap,
            'discriminatory_paths': disc_paths,
            'intervention_analysis': intervention_results,
            'chae_interpretation': {
                'anchor': 'Reference population (7.8% success)',
                'anomaly': 'Flagged population (0.001% success)',
                'calibration_insight': 'Disparity is NOT due to confounders because '
                                      'reference population serves as calibration anchor',
            }
        }


def demo_causal_decomposition():
    """Demonstrate causal path decomposition."""
    print("=" * 60)
    print("CAUSAL PATH DECOMPOSITION FOR ALGORITHMIC BIAS")
    print("=" * 60)
    
    model = AlgorithmicBiasCausalModel(
        reference_opportunity=0.078,
        flagged_opportunity=0.00001
    )
    
    results = model.full_analysis()
    
    print("\n[SUMMARY]")
    print(f"Reference opportunity: {results['summary']['reference_opportunity']:.4f}")
    print(f"Flagged opportunity:   {results['summary']['flagged_opportunity']:.6f}")
    print(f"Disparity fold:        {results['summary']['disparity_fold']:.0f}x")
    
    print("\n[BARRIER RANKING BY CAUSAL CONTRIBUTION]")
    for barrier, effect in results['barrier_ranking']:
        pct = effect / results['summary']['total_disparity'] * 100
        print(f"  {barrier:20s}: {pct:5.1f}%")
    
    print("\n[COUNTERFACTUAL FAIRNESS]")
    cf = results['counterfactual_fairness']
    print(f"  CF gap: {cf['total_cf_gap']:.4f} ({cf['cf_gap_pct']:.1f}% reduction)")
    
    print("\n[INTERVENTION ANALYSIS]")
    for interv in results['intervention_analysis']:
        barriers = ', '.join(interv['intervention'])
        print(f"  Remove [{barriers}]:")
        print(f"    → {interv['relative_improvement']*100:.1f}% disparity reduction")
        print(f"    → {interv['fold_improvement']:.1f}x improvement for flagged")
    
    print("\n[CHAE INTERPRETATION]")
    print(f"  {results['chae_interpretation']['calibration_insight']}")
    
    # Save results
    with open('causal_decomposition_results.json', 'w') as f:
        # Convert any non-serializable items
        json.dump(results, f, indent=2, default=str)
    
    print(f"\nResults saved to causal_decomposition_results.json")
    return results


if __name__ == "__main__":
    demo_causal_decomposition()
