"""Summary PDF (reports/SUMMARY.pdf): what the tool does, the numbers with their spread over 10 training seeds, the
no-reviewer mode, multi-label calls, fab integration, trend alerts, unknown patterns and the caveats.
Numbers are read from reports/ or models/final/, except the seed-0 analyses (attribution, unknown-pattern clusters,
semi-supervised test), which are labelled as such, and the synthetic results of the tool before its second check."""
import json, os
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Image, Table, TableStyle, Spacer, PageBreak, KeepTogether

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = os.path.join(ROOT, "reports")
st = getSampleStyleSheet()
H = ParagraphStyle("h", parent=st["Heading2"], fontSize=11, spaceBefore=5, spaceAfter=2)
B = ParagraphStyle("b", parent=st["BodyText"], fontSize=8.4, leading=10.6, spaceAfter=3)
T = ParagraphStyle("t", parent=st["Title"], fontSize=15, spaceAfter=2)
S = ParagraphStyle("s", parent=B, fontSize=7.4, leading=9.2, textColor=colors.HexColor("#555555"))
J = lambda p: json.load(open(os.path.join(R, p)))
ev = J("eval/evaluation.json")["supervised"]; ev0 = J("eval_seed0/evaluation.json"); cal = json.load(open(f"{ROOT}/models/final/calibration.json"))
ss = J("seed_study.json"); sm = ss["summary"]; best = ss["best_seed_by_val_macro_f1"]; rt = J("routing_test.json"); tp = J("throughput.json")
ng = J("novelty_gate.json"); ab = J("attribution/ablation.json"); ml = J("multilabel_eval.json")["ml_joint"]; tr = J("trends_eval.json")
el = J("edge_loc_fix.json"); sens = json.load(open(f"{ROOT}/models/final/sensitivity.json"))["levels"]; nr = cal["no_review"]; ck, sc = nr["checker"], nr["second_check"]
two = J("second_check.json"); L2 = two["levels"]; one, both = L2["default"]["first_check_only"], L2["default"]["both_checks"]
cib = lambda d, k, n=1: "%s [%s, %s]" % (pct(d[k + "_rate"], n), pct(d[k + "_ci95"][0], n), pct(d[k + "_ci95"][1], n))
ens = J("synth/eval_multilabel_ensemble.json"); tta = J("synth/eval_multilabel_tta.json"); now = tta["test"]["picked"]; pj = J("synth/pipeline_eval.json"); pipe, stress = pj["test"], pj["stress"]


def at_strength(c, f):
    """Share of stress-set maps of class c caught when a share f of the pattern's dies fail (mean over grids and noise)."""
    v = [x["detected_or_clear"] for k, x in stress["cells"].items() if k.split("|")[0] == c and k.split("|")[2] == f]; return sum(v) / len(v)
etch = json.load(open(f"{ROOT}/models/process/etch_meta.json")); sec = J("process/secom/results.json")["schemes"]; dr = J("process/secom/drift.json")
m = ev["metrics"]; pct = lambda x, d=1: f"{100 * x:.{d}f}%"
ci = lambda k: "%.3f [%.3f, %.3f]" % (m[k]["value"], *m[k]["ci95"])
spread = lambda k, f=lambda v: "%.3f" % v: "%s ± %s (%s to %s)" % (f(sm[k]["mean"]), f(sm[k]["sd"]), f(sm[k]["min"]), f(sm[k]["max"]))
sp = lambda k, d=1: spread(k, lambda v: "%.*f%%" % (d, 100 * v)); bs = ss["seeds"][best]
CL = ["none", "Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch"]


def table(rows, widths, head=True, size=7.4):
    t = Table(rows, colWidths=widths)
    style = [("FONTSIZE", (0, 0), (-1, -1), size), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]
    if head: style += [("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.grey), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
    t.setStyle(TableStyle(style)); return t


P_ = lambda s: Paragraph(s, ParagraphStyle("c", parent=B, fontSize=7.4, leading=9))
weak = sorted(CL[1:], key=lambda c: m["recall_" + c]["value"])[:2]
story = [Paragraph("Wafer triage: automatic defect calls for wafer test maps, and two sensor datasets", T),
         Paragraph("A CPU-only tool that reads wafer test maps (STDF, SEMI E142, CSV), says which defect pattern each wafer shows, "
                   "flags new patterns and unknown products, and watches each product and tester for trends. Built on WM-811K (811,457 "
                   "real fab maps, 172,950 labelled) and MixedWM38 (overlapping defects). All scores below are on lots the model never saw "
                   "(lot-grouped split, 1,616 test lots, 25,935 labelled maps), with 95% intervals from resampling whole lots. The pattern CNN also "
                   "has its spread over 10 independently trained models (seeds). Sections 9 and 10 add a synthetic stress test and two process-sensor datasets "
                   "(plasma-etch traces, which work, and SECOM line sensors, which do not once tested on later units).", S),
         Paragraph("1. Headline numbers, and how much they move between training runs", H),
         Paragraph(f"The defect CNN was trained 10 times with different random seeds, same recipe. For each seed the system as it stood then (calibration, thresholds, "
                   f"first check) was rebuilt from validation lots only, then scored on test lots. The shipped model is seed {best}, chosen by "
                   f"<b>validation</b> macro-F1 (the rule that also picks each run's epoch); test lots played no part in the choice. The other nine were deleted.", B),
         table([["", "Shipped model (seed %s)" % best, "10 seeds: mean ± sd (min to max)"],
                ["Macro-F1, 9 classes", ci("macro_f1"), spread("test_macro_f1")],
                ["Maps sorted automatically at ≥99% accuracy", f"{pct(bs['auto_coverage_test'])} at {pct(bs['auto_accuracy_test'])}", sp("auto_coverage_test")],
                ["No reviewer: real defects missed", cib(both, "miss", 2), "not measured for the second check"],
                ["No reviewer: good wafers flagged", cib(both, "false_alarm"), "not measured for the second check"],
                ["   first check alone: missed", cib(one, "miss", 2), sp("checker_test_miss", 2)],
                ["   first check alone: flagged", cib(one, "false_alarm"), sp("checker_test_false_alarm")],
                ["Calibration error after scaling (ECE)", "%.4f" % cal["ece_test_scaled"], spread("test_ece", lambda v: "%.4f" % v)]],
               [62 * mm, 45 * mm, 70 * mm]),
         Paragraph("The 10-seed study is older than the second check (section 2), which was trained once, so its run-to-run spread is unknown. The seed columns also "
                   "use a first check fitted on WM-811K alone; the shipped one adds MixedWM38 training wafers (section 3). Seed choice moves macro-F1 by about "
                   "±%.3f: differences smaller than that between two variants are not real." % sm["test_macro_f1"]["sd"], S),
         Image(f"{R}/confusion_matrix.png", width=84 * mm, height=71 * mm),
         Paragraph(f"Class-weighted cross-entropy (weight ∝ 1/√count) handles the 85% \"none\" majority. Weakest classes: {weak[0]} (recall "
                   f"{m['recall_' + weak[0]]['value']:.2f}) and {weak[1]} ({m['recall_' + weak[1]]['value']:.2f}); most errors are confusions with \"none\", "
                   f"not between patterns. Logistic regression on 10 hand-made features scored 0.69 on the same split.", B),
         Paragraph("2. No-reviewer mode: about 1% missed defects without a human", H),
         Paragraph(f"With no reviewer, every wafer gets an automatic call. A CNN-only rule at 1% validation misses flagged {pct(nr['test_false_alarm_rate_on_good'])} of good test "
                   f"wafers. Two checks bring that down. The <b>first check</b> (gradient boosting on the CNN's 9 calibrated probabilities plus 21 shape features at the "
                   f"map's full resolution) now only picks out suspicious wafers. The <b>second check</b> looks at those again and throws out false alarms. Together they miss "
                   f"<b>{pct(both['miss_rate'], 2)}</b> of real defects ({both['missed']} of {two['test_defects']:,}) and flag <b>{pct(both['false_alarm_rate'])}</b> of good wafers "
                   f"({both['false_alarms']} of {two['test_good']:,}), about {round(5000 * both['false_alarm_rate'] * 0.85)} false alarms a day at 5,000 wafers; the first check alone "
                   f"gave about {round(5000 * one['false_alarm_rate'] * 0.85)}.", B),
         Paragraph("<b>Why it works:</b> a CNN is over-confident on its own training wafers, so the first check could only learn from the validation lots (3,829 defects). Four "
                   "detectors, each blind to a quarter of the training lots, give fair scores there too, so the second check learns from about 21,700 defects, with no new "
                   "data. It also gets 34 measurements of whether any spot, line or ring fails more than chance would give. Each product can pick its own level:", B),
         table([["Level", "Target misses", "Missed on test", "with first check alone", "Good flagged on test", "with first check alone"]] +
               [[k, pct(v["target_miss_rate"], 1), pct(v["both_checks"]["miss_rate"], 2), pct(v["first_check_only"]["miss_rate"], 2),
                 pct(v["both_checks"]["false_alarm_rate"], 1), pct(v["first_check_only"]["false_alarm_rate"], 1)] for k, v in L2.items()],
               [22 * mm, 25 * mm, 28 * mm, 38 * mm, 33 * mm, 36 * mm]),
         Paragraph(f"<b>The trade:</b> at the default level the second check halves false alarms but misses {both['missed'] - one['missed']} more defects, mostly Loc and Edge-Loc. The strict level "
                   f"beats the old default on both counts. Blending the models or using a cut-off per defect type did not get strict's misses at the default's false "
                   f"alarms (tried on validation lots). Thresholds come from validation lots; the design was fixed before the test lots were scored.", B),
         Paragraph("3. Fixing the weak spot: Edge-Loc on MixedWM38", H),
         Paragraph(f"The first check had only seen WM-811K, and on the MixedWM38 test split it missed {pct(el['A_wm_validation_only']['mwm_test_edge_loc_single_miss'])} of "
                   f"single Edge-Loc wafers. Adding the MixedWM38 training and validation wafers to its training rows, weighted so both sources count "
                   f"equally, took that to <b>{pct(ck['mixedwm38_test_edge_loc_single_miss_rate'])}</b>. The second check keeps it: with both, "
                   f"{pct(sc['mixedwm38_test_any_defect_miss_rate'])} of defect wafers in the MixedWM38 test split are missed. Caution: MixedWM38's train and test splits come from one partly simulated source "
                   f"(near-duplicates were kept on one side of the split), and its test split has only {ck['mixedwm38_test_normal_maps']} normal wafers, so the "
                   f"false-alarm side is barely measured there.", B),
         Paragraph("4. Overlapping defects (multi-label)", H),
         Paragraph(f"A second CNN with one yes/no output per defect type, trained on WM-811K plus MixedWM38 at 52×52, names every type on a wafer. On the MixedWM38 "
                   f"test split: mean per-type F1 {ml['mwm']['mean_label_f1']:.3f} [{ml['mwm']['mean_label_f1_ci'][0]:.3f}, {ml['mwm']['mean_label_f1_ci'][1]:.3f}], exact set "
                   f"of types on {pct(ml['mwm']['exact_match'])} of wafers. On WM-811K test lots it keeps macro-F1 {ml['wm811k']['macro_f1_9class']:.3f}, so learning mixed "
                   f"defects cost nothing on real single defects. A model trained on MixedWM38 alone scored 0.31 there. (One seed: at about 80 minutes per run on "
                   f"this machine, the 10-seed study covered the defect CNN only.) Since then a second type model trained the same way plus synthetic maps is "
                   f"averaged in, and each map is scored in four quarter turns (section 9). As shipped, MixedWM38 exact set is {pct(now['mixedwm38_test']['exact_set'])} and "
                   f"WM-811K macro-F1 {now['wm811k_test_macro_f1_9class']:.3f}.", B),
         Paragraph("5. Fits into a fab: formats, deployment, reviewer, trends", H),
         Paragraph("<b>In and out:</b> reads STDF V4 (lot, product, tester, time, hard and soft bins per die), SEMI E142 XML and CSV; writes CSV, JSON and E142 with the "
                   "call stored as an extra overlay. <b>Runs as</b> a command, a web API with a key, or a watched drop folder; one Docker image (310 MB, NumPy only, "
                   "CPU, non-root) on-site. Every wafer goes into a history database. <b>Per-product settings:</b> passing bins, bin names, sensitivity level and "
                   "alert rule. <b>Pilot report:</b> one command scores a folder of a fab's own files and writes a short summary with no maps in it. <b>Reviewer workspace:</b> a keyboard-driven queue with the reasons in plain words, the most similar confirmed wafers, a bin view "
                   "that says which tester bin a pattern is made of, a lot view, and a corrections log that becomes training data.", B),
         Paragraph(f"<b>Trend alerts:</b> per product and per tester, the newest lot is tested against the 20 lots before it (one-sided binomial test, false-alarm "
                   f"level shared over every product, tester and type). On WM-811K lots it fired {tr['unmodified']['alerts_per_100_lots']:.1f} times per 100 lots on the "
                   f"data as it is (some look like real excursions). With a simulated scratch problem on 20% of wafers it fired within 3 lots in "
                   f"{pct(tr['injected']['20%']['detected_when_lots_have_10plus_wafers'], 0)} of trials where lots held 10 or more wafers, and in "
                   f"{pct(tr['injected']['30%']['detected_when_lots_have_10plus_wafers'], 0)} at 30%.", B),
         Table([[Image(f"{R}/screens/trends_page.png", width=72 * mm, height=72 * mm * 1910 / 1560),
                 [Image(f"{R}/screens/reviewer_bins.png", width=100 * mm, height=100 * mm * 1160 / 1950), Spacer(1, 3 * mm),
                  Paragraph("Left: Trends page with the demo history (testers, times and the tester-T3 scratch problem are simulated; WM-811K has none). "
                            "Above: reviewer workspace, bin view (demo bins simulated; no public wafer data carries bin codes).", S)]]],
               colWidths=[76 * mm, 104 * mm], style=[("VALIGN", (0, 0), (-1, -1), "TOP")]),
         PageBreak(),
         Paragraph("6. Unknown patterns: one new defect signature found", H),
         Paragraph("Each unlabelled map was scored by its distance to the nearest labelled maps in the CNN's embedding; the most unusual 3.4% were clustered (UMAP + "
                   "HDBSCAN, 14 clusters, most with Jaccard stability ≥ 0.9). Checked at native resolution, cluster <b>N10</b> is new: 1,452 of the 5,224 maps of "
                   "the 40×40 product (68 lots) fail in a fixed period-4 row pattern, two rows failing and two passing, always at the same phase and never in "
                   "columns. Annotators labelled none of them. The fixed phase points at test hardware or the reticle rather than the process. The model "
                   "called 36% of them \"Random\", so a rule now routes period-4 row stripes separately. Five other clusters are a storage quirk of never-labelled "
                   "products (the same empty rows on every map), on which the model is confidently wrong, which is why maps of unseen products are routed by rule.", B),
         Image(f"{R}/new_clusters.png", width=118 * mm, height=85 * mm),
         Paragraph("7. Calibration and routing", H),
         Image(f"{R}/calibration.png", width=118 * mm, height=51 * mm),
         Paragraph(f"Temperature scaling (T = {cal['temperature']:.2f}, fitted on validation lots) brings the expected calibration error from {cal['ece_test_raw']:.3f} to "
                   f"{cal['ece_test_scaled']:.4f} on test. With a reviewer, a map goes to a human if its confidence is below {cal['auto_accept_confidence']:.3f} (99% "
                   f"accuracy on validation), it is unlike every labelled map, it shows row stripes, or its product was never labelled. On test lots "
                   f"{pct(rt['auto_share'])} are routed automatically at {pct(rt['auto_accuracy'])} accuracy; {rt['true_defects_auto_routed_as_none']} of "
                   f"{rt['true_defects']:,} real defects are auto-routed as \"none\". Without the unseen-product rule, "
                   f"{100 * ng['unlabelled_maps_of_products_never_labelled']['share_auto_and_not_flagged']:.0f}% of unseen-product maps would be auto-routed. "
                   f"Speed on one CPU core: {tp['batch_256']['maps_per_second']:.0f} maps/s for sorting with a reviewer (measured before the type models were added), and "
                   f"{tp['no_reviewer_full_path']['maps_per_second_numpy']:.0f} (NumPy, what the Docker service runs) to {tp['no_reviewer_full_path']['maps_per_second_pytorch']:.0f} (PyTorch) maps/s for "
                   f"the full no-reviewer path with both checks and type naming, on a batch rich in defects. Even the slower figure is about "
                   f"{round(tp['no_reviewer_full_path']['maps_per_second_numpy'] * 3600, -4):,.0f} wafers an hour, so compute is not the constraint.", B),
         Paragraph("8. Earlier checks (run on the seed-0 model)", H),
         Paragraph(f"<b>Semi-supervised:</b> pretraining on 617,026 unlabelled maps (masked-patch reconstruction) changed macro-F1 by "
                   f"{ev0['paired_differences']['semisup-supervised']['value']:+.3f} [{ev0['paired_differences']['semisup-supervised']['ci95'][0]:+.3f}, "
                   f"{ev0['paired_differences']['semisup-supervised']['ci95'][1]:+.3f}], well inside the seed-to-seed spread above: no gain. "
                   f"<b>Attribution:</b> integrated gradients and ablation show the model looks at the failing dies, not the map edge: removing edge-band failures "
                   f"changes 99% of Edge-Ring calls but 7% of Center calls. It uses the wafer outline as a reference frame, and with every failing die removed it "
                   f"still calls {ab['A_pred_distribution']['Loc']:,} of 25,935 test maps \"Loc\" because it never saw a clean wafer; clean wafers are routed by rule.", B),
         PageBreak(),
         Paragraph("9. Synthetic wafers: where the tool breaks, and naming mixed defects", H),
         Paragraph(f"A rule-based generator draws wafer maps with no third-party data (grids 18 to 120 dies, flats, edge exclusion, uneven background noise, "
                   f"pattern strength 50 to 100%). A held-out synthetic test set (16,500 maps, never trained on or used for a threshold) shows where the "
                   f"no-reviewer pipeline breaks: it misses {pct(pipe['defect_miss_rate'])} of synthetic defects ({pct(both['miss_rate'], 2)} on WM-811K) and flags "
                   f"{pct(pipe['false_alarm_rate_on_none'])} of synthetic good wafers. Before the second check that was 5.2% and 12.5%. On a harder set of deliberately faint "
                   f"patterns and heavy noise it misses {pct(stress['defect_miss_rate'])} (25.0% before) and flags {pct(stress['false_alarm_rate_on_none'])} (24.1% before): "
                   f"some very faint defects are the price of fewer false alarms. When only half of a pattern's dies fail, it catches {pct(at_strength('Scratch', '0.5'), 0)} of "
                   f"scratches, {pct(at_strength('Edge-Ring', '0.5'), 0)} of edge rings, {pct(at_strength('Edge-Loc', '0.5'), 0)} of Edge-Loc and {pct(at_strength('Loc', '0.5'), 0)} of Loc.", B),
         Paragraph(f"The weakest spot was naming every type on mixed wafers drawn in a style the type model had not seen: only "
                   f"{pct(ens['test']['shipped']['synthetic_test_mixed_exact'])} of synthetic mixed wafers got exactly the right set. A type model retrained with "
                   f"synthetic maps fixed most of that but lost {-100 * ens['test']['synthetic_model_alone']['vs_shipped']['mixedwm38_exact']['diff']:.1f} points on "
                   f"MixedWM38, so it was not swapped in. Instead the two models are averaged (weight {tta['picked']['w']} on the synthetic-trained one) over four quarter turns of "
                   f"each map, both chosen on validation sets only. That keeps the real-data results and gains on the new style (full no-reviewer pipeline, synthetic mixed "
                   f"wafers named exactly: {pct(pipe['per_class']['mixed']['types_exact'])}):", B),
         table([["Type model", "MixedWM38 exact set", "WM-811K macro-F1", "Synthetic mixed wafers exact"],
                ["Before (single model)", pct(ens['test']['shipped']['mixedwm38_test']['exact_set']), "%.3f" % ens['test']['shipped']['wm811k_test_macro_f1_9class'], pct(ens['test']['shipped']['synthetic_test_mixed_exact'])],
                ["Synthetic-trained model alone", pct(ens['test']['synthetic_model_alone']['mixedwm38_test']['exact_set']), "%.3f" % ens['test']['synthetic_model_alone']['wm811k_test_macro_f1_9class'], pct(ens['test']['synthetic_model_alone']['synthetic_test_mixed_exact'])],
                ["First version: average, one view", pct(tta['test']['shipped_pr3']['mixedwm38_test']['exact_set']), "%.3f" % tta['test']['shipped_pr3']['wm811k_test_macro_f1_9class'], pct(tta['test']['shipped_pr3']['synthetic_test_mixed_exact'])],
                ["Shipped: average, four turns", pct(now['mixedwm38_test']['exact_set']), "%.3f" % now['wm811k_test_macro_f1_9class'], pct(now['synthetic_test_mixed_exact'])]],
               [55 * mm, 35 * mm, 35 * mm, 45 * mm]),
         Paragraph(f"Against the single model, paired over the same maps: MixedWM38 exact {100 * now['vs_single_model']['mixedwm38_exact']['diff']:+.1f} points "
                   f"[{100 * now['vs_single_model']['mixedwm38_exact']['ci95'][0]:+.1f}, {100 * now['vs_single_model']['mixedwm38_exact']['ci95'][1]:+.1f}], "
                   f"synthetic mixed exact {100 * now['vs_single_model']['synthetic_mixed_exact']['diff']:+.1f} points "
                   f"[{100 * now['vs_single_model']['synthetic_mixed_exact']['ci95'][0]:+.1f}, {100 * now['vs_single_model']['synthetic_mixed_exact']['ci95'][1]:+.1f}]. "
                   f"Caution: the synthetic test set comes from the same generator the second model trained on, so part of that gain is learning the generator; "
                   f"only real mixed-defect wafers from a fab can show how much carries over. Fine-tuning the single model on synthetic maps (while keeping it "
                   f"close to its old outputs on real maps) was also tried and lost real-data accuracy without matching the gain. One training seed each.", S),
         Paragraph("10. Process sensor data: a separate model that works, and one that does not", H),
         Paragraph(f"<b>Plasma etch (Olszewski, CMU 2001).</b> 1,194 wafers, each with six chamber sensor traces (RF power, pressure, two emission lines, DC "
                   f"bias); 127 abnormal. Run ids alone would give the label away (most runs hold only normal or only abnormal wafers), so whole production "
                   f"runs are held out. Gradient boosting on the resampled traces reaches ROC AUC {etch['grouped_by_run']['roc_auc']['value']:.3f} "
                   f"[{etch['grouped_by_run']['roc_auc']['ci95'][0]:.3f}, {etch['grouped_by_run']['roc_auc']['ci95'][1]:.3f}]; with thresholds chosen on training runs "
                   f"it catches {etch['out_of_fold_fold_thresholds']['abnormal_caught']} abnormal wafers and flags {etch['out_of_fold_fold_thresholds']['normal_flagged']} normal ones "
                   f"(run length alone: AUC {etch['grouped_by_run']['length_only_roc_auc']['value']:.2f}). Most abnormal wafers are deliberately odd test wafers, which "
                   f"are easy; true process faults are rare in the data. It is in the demo as the Etch sensors page (NumPy only, synthetic example wafers, "
                   f"since the raw data states no licence and is not redistributed).", B),
         Paragraph(f"<b>SECOM (UCI, CC BY 4.0).</b> 1,567 units, 590 anonymised sensors, 104 fails. Shuffled cross-validation gives ROC AUC "
                   f"{sec['LEAKED_shuffled']['models']['gradient_boosting']['roc_auc']['value']:.2f}, like the published baselines; trained on earlier units and tested "
                   f"on later ones it gives {sec['time_ordered']['models']['logistic_l2']['roc_auc']['value']:.2f}, barely above chance. The timestamp alone reaches "
                   f"{dr['time_only']['shuffled_cv_auc']:.2f} under shuffling, fails come in bursts (next unit fails {pct(dr['bursts']['p_fail_after_fail'], 0)} of the time after a fail, "
                   f"{pct(dr['bursts']['p_fail_after_pass'], 0)} after a pass), the first and second halves of the period are told apart from the sensors with AUC "
                   f"{dr['adversarial_first_vs_second_half_auc']:.3f}, and the sensors that separate fails in one half are not the ones that do in the other "
                   f"(effect-size correlation {dr['effect_size_first_vs_second_half']['correlation']:.2f}). SECOM's published accuracy is mostly leakage across time; "
                   f"it is kept as a write-up on drift (reports/process/secom/WHY_SECOM_FAILS.md), not shipped.", B),
         Image(f"{R}/process/secom/drift.png", width=180 * mm, height=50 * mm),
         Paragraph("11. Caveats", H),
         Paragraph("All data is public and historical: WM-811K (one fab, years old, pass/fail only) and MixedWM38 (partly simulated, no lots). Nothing here shows the "
                   "numbers hold on a fab's current production. That needs a shadow-mode pilot on real STDF data with bins, with reviewer corrections fed back "
                   "into training. The labelled set holds almost no clean wafers and none from 7+ products; the routing rules cover both, the model alone does not. "
                   "Labels limit it too: many good wafers it still flags look like faint real patterns labelled \"none\", and the defects it finds hardest look much like good "
                   "wafers, so new labelled wafers would probably help more than more tuning. "
                   "Bins are carried and shown but not learned from. The sensor datasets come from other fabs and years and cannot be joined to the maps.", B)]
SimpleDocTemplate(f"{R}/SUMMARY.pdf", pagesize=A4, leftMargin=14 * mm, rightMargin=14 * mm, topMargin=11 * mm, bottomMargin=10 * mm,
                  title="Wafer triage summary").build(story)
print("ok")
