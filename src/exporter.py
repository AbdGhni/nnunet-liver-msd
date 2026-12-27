"""Rassemble ce qu'il faut garder : prédictions, annotations et, pour chaque patient, deux coupes du scanner en 8 bits.

Fenêtre -100 à 200 UH. Coupes : tumeur annotée la plus grande (à défaut foie), et tumeur prédite la plus grande (à défaut foie).
"""
import argparse
import glob
import json
import os
import shutil

import nibabel as nib
import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--resultats", required=True); ap.add_argument("--brut", required=True); ap.add_argument("--sortie", default="export")
a = ap.parse_args(); index = {}
for d in ("references", "coupes"): os.makedirs(f"{a.sortie}/{d}", exist_ok=True)
for f in sorted(glob.glob(f"{a.resultats}/fold_[0-4]/validation/liver_*.nii.gz")):
    if not os.path.exists(os.path.join(os.path.dirname(f), "summary.json")): continue   # pli interrompu
    pli = f.split("fold_")[1][0]; n = os.path.basename(f)[:9]
    os.makedirs(f"{a.sortie}/predictions/fold_{pli}", exist_ok=True); shutil.copy(f, f"{a.sortie}/predictions/fold_{pli}/"); shutil.copy(f"{a.brut}/labelsTr/{n}.nii.gz", f"{a.sortie}/references/")
    r, p = (np.asarray(nib.load(x).dataobj).round().astype(np.uint8) for x in (f"{a.brut}/labelsTr/{n}.nii.gz", f))
    im = nib.load(f"{a.brut}/imagesTr/{n}_0000.nii.gz"); index[n] = {"pli": int(pli), "axes": "".join(nib.aff2axcodes(im.affine)), "pas_mm": [float(z) for z in im.header.get_zooms()[:3]], "forme": list(im.shape)}
    for nom, m in (("annotee", r), ("predite", p)):
        t = (m == 2).sum((0, 1)); k = int(t.argmax() if t.any() else (m > 0).sum((0, 1)).argmax()); index[n][nom] = k
        x = np.asarray(im.dataobj[:, :, k], np.float32); Image.fromarray((np.clip((x + 100) / 300, 0, 1) * 255).astype(np.uint8)).save(f"{a.sortie}/coupes/{n}_{nom}.png")
json.dump(index, open(f"{a.sortie}/coupes/index.json", "w"), indent=1); print(len(index), "patients exportés")
