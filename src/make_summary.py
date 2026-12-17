"""Two-page summary PDF (reports/SUMMARY.pdf)."""
import json, os
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Image, Table, TableStyle, Spacer, PageBreak

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports")
st = getSampleStyleSheet()
H = ParagraphStyle("h", parent=st["Heading2"], fontSize=11, spaceBefore=4, spaceAfter=2)
B = ParagraphStyle("b", parent=st["BodyText"], fontSize=8.3, leading=10.4, spaceAfter=3)
T = ParagraphStyle("t", parent=st["Title"], fontSize=14, spaceAfter=2)
S = ParagraphStyle("s", parent=B, fontSize=7.3, leading=9, textColor=colors.HexColor("#555555"))
ev = json.load(open(f"{R}/eval/evaluation.json")); cal = json.load(open("models/final/calibration.json"))
rt = json.load(open(f"{R}/routing_test.json")); tp = json.load(open(f"{R}/throughput.json")); ng = json.load(open(f"{R}/novelty_gate.json"))
ab = json.load(open(f"{R}/attribution/ablation.json"))
m = ev["supervised"]["metrics"]; d = ev["paired_differences"]["semisup-supervised"]
f = lambda k, mm_=m: "%.2f" % mm_[k]["value"]
ci = lambda k, mm_=m: "%.2f [%.2f, %.2f]" % (mm_[k]["value"], *mm_[k]["ci95"])
CL = ["none", "Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch"]
story = [Paragraph("WM-811K wafer-map triage: model, unknown patterns, triage tool", T),
         Paragraph("All scores are on the lot-grouped test split (25,935 labelled maps from 1,616 lots never seen in training), with 95% CIs from resampling whole lots. 9 classes including \"none\". Accuracy is not reported as a headline: always answering \"none\" scores 85%.", S),
         Paragraph("1. Small CNN with explicit imbalance handling", H),
         Paragraph("Three-block CNN, 73k parameters, on maps resized to 32×32 (channels: on-wafer, failing die), with rotation/flip augmentation. Imbalance method: <b>class-weighted cross-entropy</b>, weight ∝ 1/√(class count) (none 0.15 … Near-full 4.6). Epoch picked by validation macro-F1. "
                   f"<b>Macro-F1 {ci('macro_f1')}</b>, balanced accuracy {ci('balanced_accuracy')}. The 10-feature logistic regression scored 0.69 on the same split.", B)]
rows = [["", *CL], ["recall", *[f("recall_" + c) for c in CL]], ["precision", *[f("precision_" + c) for c in CL]], ["test maps", *[str(sum(ev["supervised"]["confusion"][k])) for k in range(9)]]]
tb = Table(rows, colWidths=[16 * mm] + [17.5 * mm] * 9)
tb.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 7.2), ("ALIGN", (1, 0), (-1, -1), "CENTER"), ("LINEBELOW", (0, 0), (-1, 0), 0.4, colors.grey),
                        ("TOPPADDING", (0, 0), (-1, -1), 1), ("BOTTOMPADDING", (0, 0), (-1, -1), 1)]))
story += [tb, Spacer(1, 2 * mm), Image(f"{R}/confusion_matrix.png", width=105 * mm, height=88 * mm),
          Paragraph("Weakest classes: Scratch (recall 0.60; 50 of 179 called \"none\") and Loc (0.71). Most errors are confusions with \"none\", not between patterns.", B),
          Paragraph("2. Semi-supervised: no measurable gain", H),
          Paragraph("Method: self-supervised pretext on 617,026 unlabelled maps (only lots outside validation/test). Six of sixteen 8×8 patches of the failing-die channel are hidden and the network reconstructs them; its trunk then initialises the same classifier, trained with the same recipe. "
                    f"Macro-F1 {ci('macro_f1', ev['semisup']['metrics'])} against {f('macro_f1')}: paired difference <b>{d['value']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]</b>, which includes zero. Balanced accuracy fell from 0.87 to 0.85. One seed per arm, so seed-to-seed spread is not measured. The supervised model is the one deployed.", B),
          Paragraph("Attribution: does the model look at the defect or at the edge?", H),
          Paragraph("Integrated gradients on 5 correct and 5 wrong test predictions (reports/attribution). Per cell, failing dies get 1.9–5.1× the attribution of the average cell, and the edge band does not draw more attribution than the failing dies there would explain. Ablation on all test maps backs this up: removing edge-band failures changes 99% of Edge-Ring and 89% of Edge-Loc predictions but only 7% of Center and 5% of Donut. Removing interior failures changes 96% of Center and 100% of Donut, but 3% of Edge-Ring. <b>So the model looks at the defects.</b> "
                    f"Two findings to record: (a) 65–93% of total attribution mass sits on the outline channel, so the wafer outline is used as a reference frame. (b) With every failing die removed, the model still calls {ab['A_pred_distribution']['Loc']:,} of 25,935 test maps \"Loc\". It never saw a clean wafer, because only 1 labelled map has no failing die. The triage tool therefore routes wafers with zero failing dies by rule, not by the model.", B),
          Paragraph("5. Throughput", H),
          Paragraph(f"End to end on one core of a 2.3 GHz Xeon VM (resize, CNN, calibration, novelty gate, rules): <b>{tp['batch_256']['maps_per_second']:.0f} maps/s</b> in batches of 256, {tp['batch_1']['maps_per_second']:.0f} maps/s one at a time. A fab running 5,000 wafers a day needs about 10 CPU-seconds a day; compute is not the constraint. The human queue is: at {100*rt['human_share']:.1f}% that is about {int(5000*rt['human_share'])} maps a day for a reviewer, so the auto threshold is a staffing decision.", B),
          PageBreak(),
          Paragraph("3. Unknown patterns", H),
          Paragraph("First, clustering all maps (UMAP + HDBSCAN, on the self-supervised embedding and then on an outline-free polar failure descriptor) found no cluster standing apart from the known classes: one large mixed cluster plus small clusters of near-clean wafers. Both runs are kept in reports/unknown*. "
                    "The method used: score each of 150,000 unlabelled maps (≥1% failing dies) by its distance to the 10 nearest labelled training maps in the CNN embedding. The threshold is the 99th percentile of that score on labelled validation maps. "
                    f"5,092 maps (3.4%) exceed it; UMAP (5-d) + HDBSCAN on those gives 14 clusters, 13 with seed 1, 1.9% noise, most with Jaccard stability ≥ 0.9. 16 maps per cluster are rendered in reports/novel.", B),
          Image(f"{R}/new_clusters.png", width=138 * mm, height=99 * mm),
          Paragraph("What they are, checked at native resolution (reports/native): <b>N10</b> is new. 1,452 of the 5,224 maps of the 40x40 product (28%, 68 lots, every wafer in 38 of them) fail in a fixed period-4 row pattern, two rows failing and two passing, always at the same row phase and never in columns. Annotators labelled none of them, while 242 other maps of that product carry labels. The fixed phase points at test hardware or the reticle rather than the process; the data cannot tell which. The model called 36% of them \"Random\" and auto-routed them, so the router now sends period-4 row stripes to a human (fires on 3 of 172,950 labelled maps). <b>N0, N2, N3, N4, N5</b> are a data quirk: every map of those never-labelled products has the same number of empty rows inside the wafer (2 to 47), so it is how their maps are stored, not a defect. N6 and N2 fail most rows on every map of their product, which looks like a bin-coding difference. The model still calls these Edge-Ring at ≥0.99, which is why the unseen-product rule exists. Separately, 146,058 unlabelled maps (23%) have under 1% failing dies, against 95 labelled ones: the labelled set under-represents clean production wafers.", B),
          Paragraph("4. Triage tool and calibration", H),
          Image(f"{R}/calibration.png", width=138 * mm, height=59 * mm),
          Paragraph(f"Temperature scaling (T = {cal['temperature']:.2f}, fitted on validation lots) cuts expected calibration error from {cal['ece_test_raw']:.3f} to {cal['ece_test_scaled']:.3f} on test. In the 0.95–0.99 band, stated confidence averages 0.977 and observed accuracy is 0.981. "
                    f"Routing (Streamlit app, app/streamlit_app.py): a map goes to a human if its confidence is below {cal['auto_accept_confidence']:.3f} (the lowest value giving 99% accuracy on validation), if it is unlike every labelled map, if it shows period-4 row stripes, or if its grid size was never labelled. A map with zero failing dies is auto-routed as clean. "
                    f"On test lots: {100*rt['auto_share']:.1f}% auto-routed at {100*rt['auto_accuracy']:.1f}% accuracy, {100*rt['human_share']:.1f}% to a human. Of 3,829 true defects, {rt['true_defects_auto_routed_as_none']} ({100*rt['true_defects_auto_routed_as_none']/3829:.1f}%) were auto-routed as \"none\": that is the miss rate to accept or tighten. "
                    f"The calibration curve only covers labelled products. Without the product rule, {100*ng['unlabelled_maps_of_products_never_labelled']['share_auto_and_not_flagged']:.0f}% of unseen-product maps would have been auto-routed.", B),
]
SimpleDocTemplate(f"{R}/SUMMARY.pdf", pagesize=A4, leftMargin=14 * mm, rightMargin=14 * mm, topMargin=11 * mm, bottomMargin=10 * mm).build(story)
print("ok")
