"""Materialize the prespecified comparison registry without reading outcomes."""


def comparison_registry(plan):
    families = plan["families"]
    registry = []

    def add(family, baseline, candidate, binding="named"):
        registry.append({"id": f"{family}.{1 + sum(r['family'] == family for r in registry):02d}",
                         "family": family, "baseline": baseline, "candidate": candidate, "binding": binding})

    for retriever in families["H1"]["retrievers"]:
        for a, b in families["H1"]["contrasts"]:
            add("H1", f"{retriever}_DR-{a}", f"{retriever}_DR-{b}")
    h2 = families["H2"]
    for rep in h2["bm25_representations"]:
        for variant in h2["variants"]:
            for baseline in (f"S1_bm25_DR-{rep}", f"CTRL_prf+bm25_DR-{rep}"):
                add("H2", baseline, f"{variant}+bm25_DR-{rep}")
    for encoder in h2["dense_encoders"]:
        rep = h2["dense_representation"]
        for variant in h2["variants"]:
            for baseline in (f"S3_{encoder}_DR-{rep}", f"CTRL_rocchio+{encoder}_DR-{rep}"):
                add("H2", baseline, f"{variant}+{encoder}_DR-{rep}")
    if h2["include_s8_keyword_baseline"]:
        add("H2", "S8_q2q_bge-small", "S5a_kw+S8_q2q_bge-small")
    for baseline in families["H3"]["baseline_roles"]:
        add("H3", baseline, families["H3"]["candidate_role"], "pending_dev_selection")
    h4 = families["H4"]
    def cell(model, form, depth):
        return f"S6::{model}::{form}::depth{depth}::selected_first_stage"
    for model in h4["rerankers"]:
        for depth in h4["depths"]:
            for form in h4["query_forms"]:
                add("H4", "selected_first_stage", cell(model, form, depth), "pending_dev_selection")
            for form in ("title", "summary"):
                add("H4", cell(model, "full", depth), cell(model, form, depth), "pending_dev_selection")
    for depth in h4["depths"]:
        for form in h4["query_forms"]:
            add("H4", cell(h4["rerankers"][0], form, depth), cell(h4["rerankers"][1], form, depth),
                "pending_dev_selection")
    for baseline, candidate in families["D1"]["comparisons"]:
        add("D1", baseline, candidate)
    pairs = {(r["family"], r["baseline"], r["candidate"]) for r in registry}
    if len(pairs) != len(registry):
        raise ValueError("Duplicate comparisons in the registry")
    return registry
