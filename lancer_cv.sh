#!/bin/bash
# Cinq plis à la suite. Un pli validé n'est pas refait ; un pli entraîné mais non validé est seulement validé.
# L'archive /content/foie.tgz est reconstruite après chaque pli.
cd "$(dirname "$0")"
export nnUNet_raw=/content/nnUNet_raw nnUNet_preprocessed=/content/nnUNet_preprocessed nnUNet_results=/content/nnUNet_results nnUNet_n_proc_DA=2 nnUNet_def_n_proc=1
mkdir -p $nnUNet_raw $nnUNet_preprocessed $nnUNet_results journaux
D=$nnUNet_results/Dataset003_Liver/nnUNetTrainer_20epochs__nnUNetPlans__2d
B=$nnUNet_raw/Dataset003_Liver
P=$nnUNet_preprocessed/Dataset003_Liver
nvidia-smi -L; git rev-parse HEAD; date +%H:%M
pip install -q nnunetv2==2.9.0 nibabel
for i in 1 2 3; do [ -f $B/cases_msd_ids.json ] && break; python src/prepare_msd_liver.py --raw $nnUNet_raw --n_cases 40; done
[ -f $B/cases_msd_ids.json ] || { echo "téléchargement impossible"; exit 1; }
[ -f $P/pret ] || { nnUNetv2_plan_and_preprocess -d 3 -c 2d --verify_dataset_integrity -np 2 > journaux/preparation.txt 2>&1 && touch $P/pret; }
[ -f $P/pret ] || { tail -30 journaux/preparation.txt; exit 1; }
echo "données prêtes $(date +%H:%M)"
for k in 0 1 2 3 4; do
  for essai in 1 2; do
    [ -f $D/fold_$k/validation/summary.json ] && break
    c=""; ls $D/fold_$k/checkpoint_final.* > /dev/null 2>&1 && c="--val"
    timeout -k 60 100m nnUNetv2_train 3 2d $k -tr nnUNetTrainer_20epochs -device cuda $c > journaux/pli_${k}_$essai.txt 2>&1 || tail -30 journaux/pli_${k}_$essai.txt
  done
  [ -f $D/fold_$k/validation/summary.json ] || { echo "pli $k en échec $(date +%H:%M)"; continue; }
  rm -rf export; python src/exporter.py --resultats $D --brut $B --sortie export
  cp $P/splits_final.json $P/nnUNetPlans.json export/; cp -r journaux export/
  python -c "import torch, importlib.metadata as m, json; json.dump({'carte': torch.cuda.get_device_name(), 'torch': torch.__version__, 'nnunetv2': m.version('nnunetv2')}, open('export/environnement.json', 'w'))"
  tar czf /content/foie_tmp.tgz export && mv /content/foie_tmp.tgz /content/foie.tgz
  echo "pli $k terminé $(date +%H:%M)"
done
ls -l /content/foie.tgz; sha256sum /content/foie.tgz
python src/evaluer_cv.py --pred export/predictions --ref export/references --out results_cv | head -60
