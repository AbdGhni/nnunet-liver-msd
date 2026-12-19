"""Lit le résumé de validation de nnU-Net (fold 0) et produit metrics.json + une figure de coupe annotée."""
import argparse
import base64
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--val_dir", required=True)     # .../fold_0/validation
ap.add_argument("--raw", required=True)         # .../Dataset003_Liver
ap.add_argument("--out", default="results")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
S = json.load(open(os.path.join(a.val_dir, "summary.json")))
per = {}
for c in S["metric_per_case"]:
    name = os.path.basename(c["prediction_file"]).replace(".nii.gz", "")
    per[name] = {"dice_foie": c["metrics"]["1"]["Dice"], "dice_tumeur": c["metrics"]["2"]["Dice"],
                 "n_ref_tumeur_voxels": c["metrics"]["2"].get("FN", 0) + c["metrics"]["2"].get("TP", 0)}
mean = S["foreground_mean"]
cls = S["mean"]
out = {"cas_validation": len(per),
       "dice_moyen_foie": cls["1"]["Dice"], "dice_moyen_tumeur": cls["2"]["Dice"],
       "iou_moyen_foie": cls["1"]["IoU"], "iou_moyen_tumeur": cls["2"]["IoU"],
       "dice_par_cas": per}
json.dump(out, open(os.path.join(a.out, "metrics.json"), "w"), indent=1, ensure_ascii=False)
print("METRICS_JSON=" + json.dumps(out, ensure_ascii=False))

# figure : coupe avec le plus de tumeur de référence, parmi les cas de validation
best, bs, bk = None, -1, None
for name in per:
    gt = nib.load(os.path.join(a.raw, "labelsTr", name + ".nii.gz")).get_fdata()
    k = int(np.argmax((gt == 2).sum((0, 1))))
    if (gt[:, :, k] == 2).sum() > bs: best, bs, bk = name, (gt[:, :, k] == 2).sum(), k
img = nib.load(os.path.join(a.raw, "imagesTr", best + "_0000.nii.gz")).get_fdata()[:, :, bk]
gt = nib.load(os.path.join(a.raw, "labelsTr", best + ".nii.gz")).get_fdata()[:, :, bk]
pr = nib.load(os.path.join(a.val_dir, best + ".nii.gz")).get_fdata()[:, :, bk]
img = np.clip(img, -150, 250)
fig, ax = plt.subplots(1, 3, figsize=(10, 3.6))
for x, t, m in zip(ax, ("Scanner", "Référence", "Prédiction nnU-Net"), (None, gt, pr)):
    x.imshow(img.T, cmap="gray", origin="lower")
    if m is not None:
        x.imshow(np.ma.masked_where(m.T == 0, m.T), cmap="autumn", alpha=.55, origin="lower", vmin=1, vmax=2)
    x.set_title(t, fontsize=9); x.axis("off")
fig.suptitle(f"{best}, coupe {bk} (foie en jaune, tumeur en rouge)", fontsize=9)
fig.tight_layout(); p = os.path.join(a.out, "exemple_validation.jpg"); fig.savefig(p, dpi=110, pil_kwargs={"quality": 80})
b = base64.b64encode(open(p, "rb").read()).decode()
print("FIG_B64_LEN=", len(b))
for i in range(0, len(b), 3000): print("FIG_B64_%d=%s" % (i // 3000, b[i:i + 3000]))
