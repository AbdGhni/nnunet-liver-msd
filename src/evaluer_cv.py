"""Mesures de protocole_validation_croisee.md, sur les prédictions hors pli des cinq plis.

python src/evaluer_cv.py --pred predictions --ref references --out results_cv
"""
import argparse
import glob
import itertools
import json
import os

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

VOL_MIN, PART, TAILLES = 0.1, 0.10, (("moins_10_mm", 0, 10), ("10_a_20_mm", 10, 20), ("20_mm_et_plus", 20, 1e9))


def dice(a, b):
    s = int(a.sum()) + int(b.sum())
    return None if s == 0 else float(2 * int((a & b).sum()) / s)


def lesions(m, ml):
    """Étiquettes et tailles (voxels) des composantes d'au moins VOL_MIN mL."""
    l, n = ndi.label(m, np.ones((3, 3, 3), bool))
    t = np.bincount(l.ravel(), minlength=n + 1)
    return l, [(k, int(t[k])) for k in range(1, n + 1) if t[k] * ml >= VOL_MIN]


def patient(fp, fr):
    r, p = nib.load(fr), nib.load(fp)
    assert r.shape == p.shape and np.allclose(r.affine, p.affine, atol=1e-2), fp
    ml = float(np.prod(r.header.get_zooms()[:3])) / 1000
    r, p = (np.asarray(x.dataobj).round().astype(np.uint8) for x in (r, p))
    boite = ndi.find_objects(((r > 0) | (p > 0)).astype(np.uint8))[0]
    r, p = r[boite], p[boite]
    o = {"dice_foie_entier": dice(p > 0, r > 0), "dice_etiquette_foie": dice(p == 1, r == 1), "tumeur_annotee_ml": int((r == 2).sum()) * ml,
         "tumeur_predite_ml": int((p == 2).sum()) * ml, "foie_ml": int((r > 0).sum()) * ml}
    o["dice_tumeur"] = dice(p == 2, r == 2) if o["tumeur_annotee_ml"] > 0 else None
    lr, tr = lesions(r == 2, ml); lp, tp = lesions(p == 2, ml)
    touche = np.bincount(lr[p == 2], minlength=lr.max() + 1); juste = np.bincount(lp[r == 2], minlength=lp.max() + 1)
    o["lesions"] = [{"diametre_mm": float((6 * n * ml * 1000 / np.pi) ** (1 / 3)), "part_predite": round(float(touche[k] / n), 4), "trouvee": bool(touche[k] / n >= PART)} for k, n in tr]
    o["lesions_predites"] = len(tp); o["fausses_lesions"] = int(sum(juste[k] == 0 for k, _ in tp))
    return o


def intervalle(v, n=10000):
    v = np.array(v, float); b = v[np.random.default_rng(0).integers(0, len(v), (n, len(v)))].mean(1)
    return {"n": len(v), "moyenne": float(v.mean()), "ic95": np.percentile(b, [2.5, 97.5]).tolist(), "mediane": float(np.median(v)), "min": float(v.min()), "max": float(v.max())}


def groupes_de_4(P, c):
    """Moyenne sur toutes les combinaisons de 4 patients ; les valeurs absentes sont ignorées."""
    v = np.array([np.nan if P[k][c] is None else P[k][c] for k in sorted(P)]); i = np.array(list(itertools.combinations(range(len(v)), 4)))
    x = np.nanmean([v[j] for j, k in enumerate(sorted(P)) if P[k]["pli"] == 0])
    ok = ~np.isnan(v[i]); vide = ~ok.any(1); m = np.where(ok, v[i], 0).sum(1)[~vide] / ok.sum(1)[~vide]
    return {"groupes": len(i), "groupes_sans_valeur": int(vide.sum()), "moyenne_20": float(np.nanmean(v)), "etendue_95": np.percentile(m, [2.5, 97.5]).tolist(), "min": float(m.min()), "max": float(m.max()), "pli_0": float(x), "rang_pli_0": float((m <= x).mean()),
            "part_a_plus_de_0.05": float((np.abs(m - np.nanmean(v)) > .05).mean()), "part_a_plus_de_0.10": float((np.abs(m - np.nanmean(v)) > .10).mean())}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="predictions"); ap.add_argument("--ref", default="references"); ap.add_argument("--out", default="results_cv"); ap.add_argument("--attendus", type=int, default=20)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    P = {}
    for f in sorted(glob.glob(f"{a.pred}/fold_*/liver_*.nii.gz")):
        n = os.path.basename(f)[:9]; assert n not in P, f"{n} prédit deux fois"
        P[n] = {"pli": int(f.split("fold_")[1][0]), **patient(f, f"{a.ref}/{n}.nii.gz")}
    assert len(P) == a.attendus, len(P)
    T = {k: v for k, v in P.items() if v["dice_tumeur"] is not None}; S = {k: v for k, v in P.items() if v["dice_tumeur"] is None}
    L = [q for v in P.values() for q in v["lesions"]]
    R = {"patients": len(P), "avec_tumeur": len(T), "sans_tumeur": sorted(S),
         "foie_entier": intervalle([v["dice_foie_entier"] for v in P.values()]), "etiquette_foie": intervalle([v["dice_etiquette_foie"] for v in P.values()]), "tumeur": intervalle([v["dice_tumeur"] for v in T.values()]),
         "tumeur_predite_a_tort_ml": {k: v["tumeur_predite_ml"] for k, v in S.items()},
         "lesions": {"annotees": len(L), "trouvees": sum(q["trouvee"] for q in L), "par_taille": {n: {"annotees": sum(x <= q["diametre_mm"] < y for q in L), "trouvees": sum(q["trouvee"] and x <= q["diametre_mm"] < y for q in L)} for n, x, y in TAILLES},
                     "predites": sum(v["lesions_predites"] for v in P.values()), "fausses": sum(v["fausses_lesions"] for v in P.values()), "fausses_par_patient_mediane": float(np.median([v["fausses_lesions"] for v in P.values()]))},
         "groupes_de_4": {c: groupes_de_4(P, c) for c in ("dice_foie_entier", "dice_tumeur")},
         "par_pli": {str(k): {c: float(np.mean(x)) if (x := [v[c] for v in P.values() if v["pli"] == k and v[c] is not None]) else None for c in ("dice_foie_entier", "dice_etiquette_foie", "dice_tumeur")} for k in sorted({v["pli"] for v in P.values()})}}
    t = sorted(T, key=lambda k: (T[k]["dice_tumeur"], k)); s = sorted(S, key=lambda k: (S[k]["tumeur_predite_ml"], k))
    R["cas"] = {**{f"centile_{q}": t[round(q / 100 * (len(t) - 1))] for q in (5, 50, 95)}, "sans_tumeur": s[(len(s) - 1) // 2] if s else None}
    json.dump(R, open(f"{a.out}/resultats.json", "w"), indent=1, ensure_ascii=False); json.dump(P, open(f"{a.out}/par_patient.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(R, indent=1, ensure_ascii=False))
