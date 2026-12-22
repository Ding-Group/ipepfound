"""Binding stability models and ensemble inference."""

# This order indexes the assay-embedding rows the FiLM heads were trained with.
ASSAY_VOCAB = {"SPA": 0, "Purified_Fluor": 1, "Cellular_Fluor": 2, "Other": 3}
ASSAYS = list(ASSAY_VOCAB)

STAB_S2_HEADS = [f"ipepfound_stab_s2_{i}.pt" for i in range(1, 9)]
