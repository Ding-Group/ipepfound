"""Decompose the outgoing triangle update h[i,j] = sum_k a[i,k] * b[j,k].

Each ordered triad (i, j | k) describes a contribution to the model's
computation. It does not establish a physical three-body interaction.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from collections.abc import Hashable, Mapping, Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TriangularRelationResult:
    """Dense result of general or contrastive triangular relational inference.

    Arrays indexed by three axes use ``[i, j, k]``: ``i`` and ``j`` are the
    ordered endpoints of the updated pair representation, while ``k`` is the
    shared third-token gate.  Arrays indexed by two axes use ``[i, j]``.
    """

    relevance: np.ndarray
    projection: np.ndarray
    hidden: np.ndarray
    edge_scale: np.ndarray
    coherence: np.ndarray
    valid_triads: np.ndarray
    mode: str
    left_relevance: np.ndarray | None = None
    right_relevance: np.ndarray | None = None

    def edge_conservation_error(self) -> np.ndarray:
        """Return ``sum_k relevance - edge_scale`` on nonzero valid edges."""
        active = self.valid_triads.any(axis=-1) & (np.sum(self.hidden * self.hidden, axis=-1) > 0)
        expected = np.where(active, self.edge_scale, 0.0)
        return self.relevance.sum(axis=-1) - expected


def _validate_factors(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(a)
    b = np.asarray(b)
    if a.ndim != 3 or b.ndim != 3:
        raise ValueError("a and b must both have shape [node, node, channel]")
    if a.shape != b.shape:
        raise ValueError(f"a and b shapes differ: {a.shape} versus {b.shape}")
    if a.shape[0] != a.shape[1]:
        raise ValueError(f"triangle factors must be square in node axes, got {a.shape}")
    if not all(np.issubdtype(x.dtype, np.floating) for x in (a, b)):
        raise TypeError("a and b must be floating-point arrays")
    return a, b


def _valid_triads(n_nodes: int, node_mask: np.ndarray | None) -> np.ndarray:
    if node_mask is None:
        mask = np.ones(n_nodes, dtype=bool)
    else:
        mask = np.asarray(node_mask, dtype=bool)
        if mask.shape != (n_nodes,):
            raise ValueError(f"node_mask must have shape {(n_nodes,)}, got {mask.shape}")
    return mask[:, None, None] & mask[None, :, None] & mask[None, None, :]


def _edge_scale(output: np.ndarray | None, hidden: np.ndarray) -> np.ndarray:
    if output is None:
        return np.linalg.norm(hidden, axis=-1)
    output = np.asarray(output)
    if output.shape[:2] != hidden.shape[:2]:
        raise ValueError(
            "output must share the two node axes of the triangle hidden update; "
            f"got {output.shape} and {hidden.shape}"
        )
    if output.ndim != 3:
        raise ValueError("output must have shape [node, node, channel]")
    return np.linalg.norm(output, axis=-1)


def _project_conservatively(
    contribution: np.ndarray,
    hidden: np.ndarray,
    edge_scale: np.ndarray,
    valid_triads: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project channel contributions onto their summed hidden direction."""
    projection = np.einsum("ijkc,ijc->ijk", contribution, hidden, optimize=True)
    denominator = np.sum(hidden * hidden, axis=-1)
    relevance = np.zeros_like(projection)
    np.divide(
        projection * edge_scale[:, :, None],
        denominator[:, :, None],
        out=relevance,
        where=denominator[:, :, None] > 0.0,
    )
    relevance = np.where(valid_triads, relevance, 0.0)
    projection = np.where(valid_triads, projection, 0.0)
    return relevance, projection


def _attribute(contribution: np.ndarray, valid: np.ndarray, output: np.ndarray | None,
               mode: str) -> TriangularRelationResult:
    """Mask invalid triads, project onto the net update and measure coherence."""
    contribution = np.where(valid[:, :, :, None], contribution, 0.0)
    hidden = contribution.sum(axis=2)
    scale = _edge_scale(output, hidden)
    scale = np.where(valid.any(axis=-1), scale, 0.0)
    relevance, projection = _project_conservatively(
        contribution, hidden, scale, valid
    )
    component_mass = np.linalg.norm(contribution, axis=-1).sum(axis=-1)
    coherence = np.zeros_like(scale)
    np.divide(
        np.linalg.norm(hidden, axis=-1),
        component_mass,
        out=coherence,
        where=component_mass > 0.0,
    )
    return TriangularRelationResult(
        relevance=relevance,
        projection=projection,
        hidden=hidden,
        edge_scale=scale,
        coherence=coherence,
        valid_triads=valid,
        mode=mode,
    )


def infer_triangular_relations(
    a: np.ndarray,
    b: np.ndarray,
    output: np.ndarray | None = None,
    node_mask: np.ndarray | None = None,
) -> TriangularRelationResult:
    """Measure how each third-token gate contributes to an outgoing triangle update.

    ``output`` may be the captured post-projection triangle update.  When it is
    supplied, each edge's contributions sum to ``norm(output[i, j])``.  Without
    it they sum to ``norm(h[i, j])``.  Signed negative values indicate a gate
    contribution that opposes the net hidden update direction.
    """
    a, b = _validate_factors(a, b)
    valid = _valid_triads(a.shape[0], node_mask)
    contribution = a[:, None, :, :] * b[None, :, :, :]
    return _attribute(contribution, valid, output, "general")


def contrast_triangular_relations(
    a_case: np.ndarray,
    b_case: np.ndarray,
    a_reference: np.ndarray,
    b_reference: np.ndarray,
    output_case: np.ndarray | None = None,
    output_reference: np.ndarray | None = None,
    node_mask: np.ndarray | None = None,
) -> TriangularRelationResult:
    """Split the case–reference difference into two symmetric terms.

    delta(a*b) = delta(a)*mean(b) + mean(a)*delta(b).

    Projecting each term gives left and right relevance, which sum to the
    total up to floating-point precision.
    """
    a_case, b_case = _validate_factors(a_case, b_case)
    a_reference, b_reference = _validate_factors(a_reference, b_reference)
    if a_case.shape != a_reference.shape:
        raise ValueError(
            "case and reference factor shapes differ: "
            f"{a_case.shape} versus {a_reference.shape}"
        )
    if (output_case is None) != (output_reference is None):
        raise ValueError("provide both output_case and output_reference, or neither")

    valid = _valid_triads(a_case.shape[0], node_mask)
    case_product = a_case[:, None, :, :] * b_case[None, :, :, :]
    reference_product = a_reference[:, None, :, :] * b_reference[None, :, :, :]
    output_delta = None
    if output_case is not None:
        output_delta = np.asarray(output_case) - np.asarray(output_reference)
    result = _attribute(case_product - reference_product, valid, output_delta, "contrast")

    delta_a = a_case - a_reference
    delta_b = b_case - b_reference
    mean_a = 0.5 * (a_case + a_reference)
    mean_b = 0.5 * (b_case + b_reference)
    left_contribution = delta_a[:, None, :, :] * mean_b[None, :, :, :]
    right_contribution = mean_a[:, None, :, :] * delta_b[None, :, :, :]
    left, _ = _project_conservatively(left_contribution, result.hidden, result.edge_scale, valid)
    right, _ = _project_conservatively(right_contribution, result.hidden, result.edge_scale, valid)
    return replace(result, left_relevance=left, right_relevance=right)


def find_equivalent_gates(
    *factor_sets: np.ndarray,
    rtol: float = 1e-6,
    atol: float = 1e-8,
) -> np.ndarray:
    """Find third-token gates with indistinguishable factor signatures.

    Each input must have shape ``[i, k, channel]``.  Supplying ``a`` and ``b``
    groups gates only when both of their full endpoint signatures agree.  For a
    contrast, supply all four case/reference factors so the quotient is valid in
    both states.  Returned integer group identifiers preserve first occurrence.
    """
    if not factor_sets:
        raise ValueError("at least one factor array is required")
    arrays = [np.asarray(values) for values in factor_sets]
    shape = arrays[0].shape
    for values in arrays:
        if values.ndim != 3 or values.shape != shape:
            raise ValueError(
                "all factor sets must share shape [endpoint, gate, channel]"
            )
    signatures = np.concatenate(
        [np.moveaxis(values, 1, 0).reshape(shape[1], -1) for values in arrays],
        axis=1,
    )
    groups = np.full(shape[1], -1, dtype=int)
    representatives: list[int] = []
    for gate_index, signature in enumerate(signatures):
        for group_index, representative in enumerate(representatives):
            if np.allclose(
                signature, signatures[representative], rtol=rtol, atol=atol,
                equal_nan=True,
            ):
                groups[gate_index] = group_index
                break
        if groups[gate_index] < 0:
            groups[gate_index] = len(representatives)
            representatives.append(gate_index)
    return groups


def _metadata(
    n_nodes: int,
    values: Sequence[str] | None,
    default_prefix: str,
    name: str,
) -> list[str]:
    if values is None:
        return [f"{default_prefix}{index}" for index in range(n_nodes)]
    if len(values) != n_nodes:
        raise ValueError(f"{name} must have {n_nodes} entries, got {len(values)}")
    return [str(value) for value in values]


def _rank_triads(
    scores: np.ndarray, coverage: float, limit: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Take a stable prefix by absolute score, keeping the full mass for coverage."""
    magnitude = np.abs(scores).ravel()
    eligible = np.flatnonzero(magnitude > 0.0)
    order = np.argsort(-magnitude[eligible], kind="stable")
    ranked = eligible[order]
    weights = magnitude[ranked]
    mass = float(weights.sum())
    if not ranked.size:
        return ranked, weights, weights, mass
    cumulative = np.cumsum(weights) / mass
    count = np.searchsorted(cumulative, coverage, side="left") + 1
    if limit is not None:
        count = min(count, limit)
    return ranked[:count], weights[:count], cumulative[:count], mass


def extract_triangular_core(
    result: TriangularRelationResult,
    coverage: float = 0.80,
    max_triads: int | None = None,
    min_coherence: float = 0.0,
    exclude_degenerate: bool = True,
    triad_mask: np.ndarray | None = None,
    node_labels: Sequence[str] | None = None,
    node_types: Sequence[str] | None = None,
    gate_groups: Sequence[Hashable] | None = None,
    gate_group_labels: Mapping[Hashable, str] | None = None,
    gate_group_types: Mapping[Hashable, str] | None = None,
    orbit_normalize: bool = False,
) -> pd.DataFrame:
    """Select triads by absolute relevance until coverage or max_triads is reached.

    With orbit_normalize, rank groups by mean relevance per member. The
    relevance column always retains the signed group total. DataFrame.attrs
    records the achieved coverage using the selected scoring rule.
    """
    if not 0.0 < coverage <= 1.0:
        raise ValueError("coverage must lie in (0, 1]")
    if max_triads is not None and max_triads < 1:
        raise ValueError("max_triads must be positive")
    if not 0.0 <= min_coherence <= 1.0:
        raise ValueError("min_coherence must lie in [0, 1]")

    relevance = np.asarray(result.relevance)
    if relevance.ndim != 3 or len(set(relevance.shape)) != 1:
        raise ValueError("result relevance must have shape [node, node, node]")
    n_nodes = relevance.shape[0]
    keep = result.valid_triads.copy()
    keep &= result.coherence[:, :, None] >= min_coherence
    if triad_mask is not None:
        triad_mask = np.asarray(triad_mask, dtype=bool)
        if triad_mask.shape != relevance.shape:
            raise ValueError(
                f"triad_mask must have shape {relevance.shape}, got {triad_mask.shape}"
            )
        keep &= triad_mask
    if exclude_degenerate:
        indices = np.arange(n_nodes)
        i, j, k = np.meshgrid(indices, indices, indices, indexing="ij")
        keep &= (i != j) & (i != k) & (j != k)

    labels = _metadata(n_nodes, node_labels, "T", "node_labels")
    types = _metadata(n_nodes, node_types, "node", "node_types")
    if gate_groups is None:
        group_ids: list[Hashable] = list(range(n_nodes))
        gate_groups_array = np.arange(n_nodes)
    else:
        if len(gate_groups) != n_nodes:
            raise ValueError(
                f"gate_groups must have {n_nodes} entries, got {len(gate_groups)}"
            )
        gate_groups_array = np.asarray(gate_groups, dtype=object)
        group_ids = list(dict.fromkeys(gate_groups_array.tolist()))

    group_members = [np.flatnonzero(gate_groups_array == gid) for gid in group_ids]

    def group_scores(values: np.ndarray) -> np.ndarray:
        masked = np.where(keep, values, 0.0)
        return np.stack([masked[:, :, idx].sum(axis=-1) for idx in group_members], axis=-1)

    grouped_relevance = group_scores(relevance)
    group_sizes = np.asarray([len(members) for members in group_members])
    group_labels = []
    group_types = []
    for group_id, members in zip(group_ids, group_members, strict=True):
        member_labels = [labels[index] for index in members]
        member_types = sorted({types[index] for index in members})
        default_label = member_labels[0] if len(member_labels) == 1 else (
            "{" + ", ".join(member_labels) + "}"
        )
        group_labels.append(
            default_label if gate_group_labels is None
            else str(gate_group_labels.get(group_id, default_label))
        )
        default_type = member_types[0] if len(member_types) == 1 else "mixed"
        group_types.append(
            default_type if gate_group_types is None
            else str(gate_group_types.get(group_id, default_type))
        )

    orbit_relevance = grouped_relevance / group_sizes[None, None, :]
    selection_score = orbit_relevance if orbit_normalize else grouped_relevance
    selected, selected_abs_score, cumulative, eligible_score_mass = _rank_triads(
        selection_score, coverage, max_triads
    )
    columns = [
        "rank", "i", "j", "k", "i_label", "j_label", "k_label",
        "k_members", "k_size", "i_type", "j_type", "k_type",
        "relevance", "absolute_relevance", "orbit_normalized_relevance",
        "selection_score", "absolute_score", "absolute_share", "score_share",
        "cumulative_coverage", "polarity", "coherence",
        "edge_scale", "degenerate", "left_relevance", "right_relevance",
        "left_fraction", "dominant_leg",
    ]
    if selected.size == 0:
        frame = pd.DataFrame(columns=columns)
        frame.attrs.update(
            requested_coverage=coverage,
            achieved_coverage=0.0,
            eligible_absolute_relevance=0.0,
            eligible_score_mass=0.0,
            mode=result.mode,
            orbit_normalized=orbit_normalize,
        )
        return frame

    needed = selected.size
    ii, jj, kk = np.unravel_index(selected, grouped_relevance.shape)

    def selected_leg(values: np.ndarray | None) -> np.ndarray:
        if values is None:
            return np.full(needed, np.nan)
        return group_scores(values)[ii, jj, kk]

    left = selected_leg(result.left_relevance)
    right = selected_leg(result.right_relevance)
    leg_mass = np.abs(left) + np.abs(right)
    left_fraction = np.full(needed, np.nan)
    np.divide(np.abs(left), leg_mass, out=left_fraction, where=leg_mass > 0.0)
    dominant = np.full(needed, "not_applicable", dtype=object)
    if result.mode == "contrast":
        dominant = np.where(
            left_fraction >= 0.60,
            "i-k leg",
            np.where(left_fraction <= 0.40, "j-k leg", "balanced"),
        )

    values = grouped_relevance[ii, jj, kk]
    selected_abs_relevance = np.abs(values)
    eligible_relevance_mass = float(np.abs(grouped_relevance).sum())
    selected_orbit_relevance = orbit_relevance[ii, jj, kk]
    selected_scores = selection_score[ii, jj, kk]
    frame = pd.DataFrame({
        "rank": np.arange(1, needed + 1),
        "i": ii,
        "j": jj,
        "k": kk,
        "i_label": [labels[index] for index in ii],
        "j_label": [labels[index] for index in jj],
        "k_label": [group_labels[index] for index in kk],
        "k_members": [
            "; ".join(labels[index] for index in group_members[group_index])
            for group_index in kk
        ],
        "k_size": [len(group_members[index]) for index in kk],
        "i_type": [types[index] for index in ii],
        "j_type": [types[index] for index in jj],
        "k_type": [group_types[index] for index in kk],
        "relevance": values,
        "absolute_relevance": selected_abs_relevance,
        "orbit_normalized_relevance": selected_orbit_relevance,
        "selection_score": selected_scores,
        "absolute_score": selected_abs_score,
        "absolute_share": selected_abs_relevance / eligible_relevance_mass,
        "score_share": selected_abs_score / eligible_score_mass,
        "cumulative_coverage": cumulative,
        "polarity": np.where(values >= 0.0, "supporting", "opposing"),
        "coherence": result.coherence[ii, jj],
        "edge_scale": result.edge_scale[ii, jj],
        "degenerate": [
            bool((i_index == j_index) or (i_index in group_members[k_index])
                 or (j_index in group_members[k_index]))
            for i_index, j_index, k_index in zip(ii, jj, kk, strict=True)
        ],
        "left_relevance": left,
        "right_relevance": right,
        "left_fraction": left_fraction,
        "dominant_leg": dominant,
    })
    frame.attrs.update(
        requested_coverage=coverage,
        achieved_coverage=float(cumulative[-1]),
        eligible_absolute_relevance=eligible_relevance_mass,
        eligible_score_mass=eligible_score_mass,
        mode=result.mode,
        excluded_degenerate=exclude_degenerate,
        n_gate_groups=len(group_ids),
        orbit_normalized=orbit_normalize,
    )
    return frame[columns]
