# Data

All analyses use the data released by Teoh et al. (2026) with their article:

> Teoh, Y. Y., Son, J.-Y., Xia, A., Bhandari, A., & FeldmanHall, O. (2026). Medial temporal lobe encodes
> cognitive maps of real-world social networks. *Proceedings of the National Academy of Sciences*, 123(16),
> e2523345123. https://doi.org/10.1073/pnas.2523345123

The data are not redistributed here. Download them from the Open Science Framework (https://osf.io/adm8v/),
where the authors deposited the data and code of the article, and copy the files below into `data/raw/teoh/`,
keeping the folder structure of the original release:

```
data/raw/teoh/
├── Data/
│   ├── pps_names.csv                    pseudonymous names and numeric ids of the 187 residents
│   ├── numerictestdata.csv              friendship judgments (100 subjects x 870)
│   ├── numeric_neural.csv               fMRI pattern similarity for every face pair (43 subjects x 231)
│   ├── ego_2_adjlist.csv                wave-2 friendship nominations
│   ├── ego_2_mutual_network.csv         reciprocated nominations
│   ├── specific_obs_ao/alllayers/       one file per resident: their distance to every tie (1.csv ... 187.csv)
│   └── modeloutputs/KC_b1_ao4/
│       └── KC_b1_ao4_subjpars.csv       Teoh et al.'s Katz parameter estimates (used only for comparison)
└── face_images/
    └── visual_similarity_rdm.csv        visual similarity (SSIM, VGG) of every pair of face photographs
```

`scripts/01_prepare_data.py` reads these files and writes everything else to `data/processed/`, which is
created by the pipeline. `data/raw/` is excluded from version control. Of `data/processed/`, only the
predictions of the trained networks (`gnn/pred_*.npz`, step 4) and the subject-parameter fits
(`subject_params/`, step 6) are included, so that the tables and figures can be reproduced without
retraining; the other files are rebuilt by steps 1-3.

Figure 4a additionally uses the MNI152 1 mm template and the Harvard-Oxford subcortical and Juelich
maximum-probability atlases (thresholded at 50%) distributed with FSL
(https://fsl.fmrib.ox.ac.uk). `scripts/09_figures.py` reads them from `$FSLDIR/data` and skips Figure 4 if
they are not found.
