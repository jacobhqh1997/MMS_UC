# MMS_UC

Research code for [Prior knowledge-guided multimodal deep learning system for biomarker exploration and prognosis prediction of urothelial carcinoma](https://doi.org/10.1038/s41746-025-02232-7). For noncommercial academic use.

Use Python 3.10 or 3.11 and a compatible PyTorch build. Run commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -m data_prepare.CT_process --help
python -m data_prepare.cut_heatmap --help
python -m Feature_extractor.radio_feature --help
python -m Feature_extractor.macro_feature --help
python -m Feature_extractor.micro_feature --help
python -m Feature_extractor.text_feature --help
python -m "Training Scripts.train_seg" -c configs/config_rnet.json
python -m "Training Scripts.train_radio_cash" --train train.csv --valid valid.csv --inputs data --output experiments/radio
python -m "Training Scripts.train_macro_cash" --train train.csv --valid valid.csv --inputs data --output experiments/macro
```

Use de-identified IDs and separate input and output directories. The survival CSV requires `id`, `OS_time`, and `OS_status` (1 = death, 0 = censored). Use a common time unit. CT and fusion also require `P` as the CT identifier. The four time intervals use training-event quartiles.

| Input directory | Files |
| --- | --- |
| `data/All/imagesTr`, `data/All/labelsTr` | `{P}org.nii.gz`, `{P}seg.nii.gz` |
| `data/radio` | `{P}rorg.nii.gz` for training or `{P}.pt` for fusion |
| `data/macro` | `{id}.npy` (local then global channels) or `{id}.pt` for fusion |
| `data/micro`, `data/text` | `{id}_features.pt`, `{id}.pt` |

Segmentation uses `data/train.csv` and `data/valid.csv` with CT identifiers in `id`. Both splits use mask-derived simulated interactions. For text extraction, provide `id` and `GT_Standardized_Report`. UNI expects prepared patches in one directory per slide.

Local weights are required for feature extraction. Global maps require CONCH and a local JSON list of eight prompts in channel order. IM-NCTNet requires the private `Networks.blocks` and `Networks.fusion` modules. The public scripts cover model development and feature extraction.

The prognosis code draws on [PathFinder](https://github.com/Biooptics2021/PathFinder) and [MCAT](https://github.com/mahmoodlab/MCAT).
