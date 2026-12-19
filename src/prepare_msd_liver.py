"""Extrait un sous-ensemble tiré au hasard (graine 0) de Task03_Liver (Medical Segmentation Decathlon)
et l'écrit au format nnU-Net v2 (Dataset003_Liver). L'archive de 29 Go est lue en flux, sans être sauvegardée."""
import argparse
import json
import os
import random
import re
import tarfile
import urllib.request

URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task03_Liver.tar"


def main(raw, n_cases, seed, max_slices):
    ds = os.path.join(raw, "Dataset003_Liver")
    os.makedirs(os.path.join(ds, "imagesTr"), exist_ok=True); os.makedirs(os.path.join(ds, "labelsTr"), exist_ok=True)
    want = set(random.Random(seed).sample(range(131), n_cases))
    got = {"img": set(), "lab": set()}
    with urllib.request.urlopen(URL) as resp, tarfile.open(fileobj=resp, mode="r|") as tar:
        for m in tar:
            mm = re.match(r".*/(imagesTr|labelsTr)/liver_(\d+)\.nii\.gz$", m.name)
            if not mm or "/._" in m.name or int(mm.group(2)) not in want: continue
            kind, cid = mm.group(1), int(mm.group(2))
            dst = os.path.join(ds, kind, f"liver_{cid:03d}" + ("_0000" if kind == "imagesTr" else "") + ".nii.gz")
            with open(dst, "wb") as f: f.write(tar.extractfile(m).read())
            got["img" if kind == "imagesTr" else "lab"].add(cid)
            if got["img"] == want and got["lab"] == want: break
    ok = sorted(got["img"] & got["lab"])
    print(len(ok), "volumes extraits :", ok)
    if max_slices:   # les scanners de plus de ~500 coupes font tomber le prétraitement nnU-Net (12 Go de RAM sur Colab)
        import nibabel as nib
        big = [c for c in ok if nib.load(os.path.join(ds, "imagesTr", f"liver_{c:03d}_0000.nii.gz")).shape[2] > max_slices]
        for c in big:
            os.remove(os.path.join(ds, "imagesTr", f"liver_{c:03d}_0000.nii.gz")); os.remove(os.path.join(ds, "labelsTr", f"liver_{c:03d}.nii.gz"))
        ok = [c for c in ok if c not in big]
        print(len(big), "volumes retirés (plus de", max_slices, "coupes) :", big); print(len(ok), "volumes conservés :", ok)
    json.dump({"channel_names": {"0": "CT"}, "labels": {"background": 0, "liver": 1, "tumor": 2},
               "numTraining": len(ok), "file_ending": ".nii.gz"}, open(os.path.join(ds, "dataset.json"), "w"), indent=1)
    json.dump(ok, open(os.path.join(ds, "cases_msd_ids.json"), "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--raw", required=True)
    ap.add_argument("--n_cases", type=int, default=40); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--max_slices", type=int, default=500)
    a = ap.parse_args(); main(a.raw, a.n_cases, a.seed, a.max_slices)
