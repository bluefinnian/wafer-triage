"""Check the NumPy twin against PyTorch on the demo batch. Usage: python check_numpy_twin.py"""
import json, os, sys
import numpy as np
import wt_infer, wt_infer_np, wt_shape, wt_shape_np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
z = np.load(os.path.join(ROOT, "app", "demo_batch.npz"), allow_pickle=False)
maps = [z[k] for k in z.files]
md = os.path.join(ROOT, "models", "final")
ok, out = True, {}
for no_review in (False, True):
    a, _ = wt_infer.Triage(md, no_review=no_review).triage(maps)
    b, _ = wt_infer_np.Triage(md, no_review=no_review).triage(maps)
    a, b = sorted(a, key=lambda r: r["index"]), sorted(b, key=lambda r: r["index"])
    res = {"maps": len(a),
           "same_route": sum(x["route"] == y["route"] for x, y in zip(a, b)),
           "same_reason": sum(x["reason"] == y["reason"] for x, y in zip(a, b)),
           "same_prediction": sum(x["predicted"] == y["predicted"] for x, y in zip(a, b)),
           "same_defect_types": sum(x.get("defect_types") == y.get("defect_types") for x, y in zip(a, b)),
           "max_abs_conf_diff": max(abs(x["confidence"] - y["confidence"]) for x, y in zip(a, b)),
           "max_abs_p_defect_diff": max(abs(x["p_any_defect"] - y["p_any_defect"]) for x, y in zip(a, b)),
           "max_abs_novelty_diff": max(abs(x["novelty"] - y["novelty"]) for x, y in zip(a, b)),
           "routed_to_human": sum(x["route"] == "human" for x in a),
           "called_defect": sum(x["predicted"] not in ("none", "clean") for x in a)}
    out["no_review" if no_review else "review"] = res
    ok &= res["same_route"] == res["same_prediction"] == res["same_reason"] == res["same_defect_types"] == len(a)
# checker parts on their own: shape features and checker scores
F0 = np.stack([wt_shape.features(m) for m in maps]); F1 = np.stack([wt_shape_np.features(m) for m in maps])
tri = wt_infer.Triage(md, no_review=True)
if tri.checker is not None:
    P, _ = tri.score(np.stack([wt_infer.resize32(m) for m in maps]))
    X = np.hstack([P, F0]); s0 = tri.checker.predict_proba(X)[:, 1]
    s1 = wt_shape_np.Checker(os.path.join(md, "checker_np.npz")).proba(X)
    out["checker"] = {"shape_features_identical": bool(np.array_equal(F0, F1)), "max_abs_score_diff": float(np.abs(s0 - s1).max()),
                      "same_side_of_threshold": int(((s0 >= tri.checker_threshold) == (s1 >= tri.checker_threshold)).sum())}
    if tri.check2:   # the full no-reviewer defect score, both checks
        twin = wt_infer_np.Triage(md, no_review=True); d0, d1, t = tri.defect_score(maps, P), twin.defect_score(maps, P), tri.checker_threshold
        out["second_check"] = {"maps_reaching_it": int((d0 > 0).sum()), "max_abs_score_diff": float(np.abs(d0 - d1).max()), "same_side_of_threshold": int(((d0 >= t) == (d1 >= t)).sum())}
        ok &= out["second_check"]["same_side_of_threshold"] == len(maps)
    ok &= out["checker"]["shape_features_identical"] and out["checker"]["same_side_of_threshold"] == len(maps)
Qa, _ = wt_infer.Triage(md).defect_types(maps); Qb, _ = wt_infer_np.Triage(md).defect_types(maps)
if Qa is not None:
    out["multilabel"] = {"max_abs_prob_diff": float(np.abs(Qa - Qb).max()),
                         "maps_with_2plus_types": int(((Qa >= wt_infer.Triage(md).ml_thr).sum(1) >= 2).sum())}
ta, tb = wt_infer.Triage(md), wt_infer_np.Triage(md)
if ta.bank is not None:
    same_sim = same_exp = 0
    for m in maps:
        sa, sb = ta.similar(m), tb.similar(m)
        same_sim += [x["labels"] for x in sa] == [x["labels"] for x in sb] and all(np.array_equal(x["map"], y["map"]) for x, y in zip(sa, sb))
        same_exp += wt_shape.explain(wt_shape.features(m)) == wt_shape_np.explain(wt_shape_np.features(m))
    out["reviewer"] = {"same_similar_wafers": int(same_sim), "same_explanations": int(same_exp)}
    ok &= same_sim == same_exp == len(maps)
print(json.dumps(out, indent=1))
sys.exit(0 if ok else 1)
