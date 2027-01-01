# Models and memory

<img src="https://huggingface.co/spaces/MedMLX/README/resolve/main/showcase/medmlx.jpg" alt="Outputs across CT, simulated FDG PET, radiographs, endoscopy and MRI" width="100%">

[Image credits](https://medmlx.org/assets/hero/credits.html)

## Models

Run `medmlx models` to see which models are installed.

| Model ID | Task | Input | Extra |
| :--- | :--- | :--- | :--- |
| `musclemap` | 113 muscle and bone structures | MRI, CT | segment |
| `totalsegmentator` | Whole-body CT segmentation | CT | segment |
| `totalsegmentator-mr` | 50 whole-body structures in MRI | MRI | segment |
| `totalsegmentator-liver-segments` | Eight Couinaud liver segments (I–VIII) | CT | segment |
| `totalsegmentator-liver-segments-mr` | Eight Couinaud liver segments (I–VIII) | MRI | segment |
| `totalsegmentator-liver-lesions` | Liver lesions | CT | segment |
| `totalsegmentator-liver-lesions-mr` | Liver lesions | MRI | segment |
| `totalsegmentator-cerebral-bleed` | Intracerebral hemorrhage | Head CT | segment |
| `totalsegmentator-pleural-effusion` | Pleural and pericardial effusion | Chest CT | segment |
| `totalsegmentator-vertebrae-mr` | 25 individual vertebrae (C1–L5) and sacrum | Spine or whole-body MRI | segment |
| `totalsegmentator-kidney-cysts` | Left and right kidney cysts | Abdominal CT | segment |
| `totalsegmentator-trunk-cavities` | Abdominal and thoracic cavities, pericardium and mediastinum | CT | segment |
| `totalsegmentator-body` | Body trunk and extremities | CT | segment |
| `totalsegmentator-body-mr` | Body trunk and extremities | MRI | segment |
| `totalsegmentator-lung-vessels` | Pulmonary airways, airway walls, arteries and veins | Chest CT | segment |
| `totalsegmentator-lung-nodules` | Lungs and pulmonary nodules | Chest CT | segment |
| `totalsegmentator-head-glands-cavities` | 19 head glands, eyes, lenses, optic nerves, pharynx and palate | Head CT | segment |
| `totalsegmentator-head-muscles` | 11 masticatory, tongue and digastric muscles | Head CT | segment |
| `totalsegmentator-headneck-bones-vessels` | 12 laryngeal cartilages, hyoid, carotid arteries and jugular veins | Head and neck CT | segment |
| `totalsegmentator-headneck-muscles` | 23 neck, scalene, pharyngeal constrictor and prevertebral muscles | Head and neck CT | segment |
| `totalsegmentator-oculomotor-muscles` | 19 orbital extraocular muscles, eyeballs, optic nerves and skull | Head CT | segment |
| `totalsegmentator-craniofacial-structures` | Mandible, skull, sinuses and dental arches | Head CT | segment |
| `totalsegmentator-abdominal-muscles` | 22 abdominal, paraspinal and thoracic wall muscles | Trunk CT | segment |
| `totalsegmentator-ventricle-parts` | 12 lateral, third and fourth cerebral ventricle subparts | Head CT | segment |
| `totalsegmentator-hip-implant` | Hip implant | Pelvic CT | segment |
| `totalsegmentator-breasts` | Breast tissue | Chest CT | segment |
| `totalsegmentator-vertebrae-body` | Vertebral bodies and intervertebral discs | Spine CT | segment |
| `totalsegmentator-teeth` | 77 maxillofacial, individual FDI tooth and dental pulp structures | Head CT or CBCT | segment |
| `mlx-segment-ct`, `mlx-segment-ctmr` | Automatic and point-prompted segmentation (VISTA-3D) | CT, MRI | segment |
| `nnunet` | Segment with a local nnU-Net model folder | Single- or multichannel volume | segment |
| `nnunet-liver`, `nnunet-pancreas`, `nnunet-autopet`, `nnunet-brats2021` | Organ and tumor segmentation (nnU-Net v2) | CT, PET/CT, brain MRI | segment |
| `nnunet-hepaticvessel` | Hepatic vessels and liver tumors | Portal venous CT | segment |
| `nnunet-veela` | Liver, hepatic veins and portal veins | Portal venous CT | segment |
| `nnunet-atlas2023-liver` | Liver and tumor in hepatocellular carcinoma | Contrast-enhanced T1 MRI | segment |
| `nnunet-aortaseg2024` | 23 aortic zones and arch, visceral and iliac branches | CTA | segment |
| `nnunet-panorama` | PDAC, peripancreatic vessels, pancreas and ducts | Contrast CT | segment |
| `nnunet-kits2023` | Kidneys, renal tumors and cysts | Contrast CT | segment |
| `nnunet-kipa2022` | Renal veins, kidneys, renal arteries and tumors | Renal CTA | segment |
| `nnunet-topcow2024` | 13 Circle of Willis cerebral artery segments | Brain CTA, MRA | segment |
| `nnunet-parse2022` | Pulmonary arterial tree | CTPA | segment |
| `nnunet-spider` | Lumbar vertebrae, intervertebral discs and spinal canal | Sagittal spine MRI | segment |
| `nnunet-mnms` | Left ventricle cavity, myocardium and right ventricle | Short-axis cine MRI | segment |
| `nnunet-imagecas` | Coronary arterial tree | Coronary CTA | segment |
| `nnunet-isles2022` | Ischemic stroke lesions | ADC and DWI brain MRI | segment |
| `nnunet-mama-mia` | Breast tumors | Three-phase breast DCE-MRI | segment |
| `nnunet-lidc-idri` | 3D lung nodules (>= 3 mm) | Chest CT | segment |
| `nnunet-msd-lung` | Non-small cell lung cancer tumors | Chest CT | segment |
| `nnunet-atm2022` | Pulmonary airway tree | Chest CT | segment |
| `nnunet-aeropath` | Lungs and airways | Chest CT | segment |
| `nnunet-ribfrac` | Rib fractures | Chest CT | segment |
| `nnunet-cirrmri600` | Cirrhotic and non-cirrhotic liver | T1 or T2 abdominal MRI | segment |
| `nnunet-lld-mmri` | Focal liver lesions | Abdominal MRI | segment |
| `nnunet-trials2025-task3` | Liver and liver lesions across phases | Abdominal CT | segment |
| `nnunet-mre-bowel` | 10 gastrointestinal tract structures | MR enterography | segment |
| `nnunet-msd-colon` | Primary colon cancer | Abdominal CT | segment |
| `nnunet-nci-isbi2013` | Prostate peripheral zone and central gland | T2 prostate MRI | segment |
| `nnunet-msd-prostate` | Prostate peripheral and transition zones | T2 and ADC MRI | segment |
| `nnunet-fedbca` | Bladder tumors | Pelvic MRI | segment |
| `nnunet-cc-tumor-heterogeneity` | Cervix and cervical tumors | Pelvic MRI | segment |
| `nnunet-adrenal-acc-ki67` | Adrenocortical carcinoma | Abdominal CT | segment |
| `nnunet-brain-mets-lung-mri` | Brain metastasis whole tumor and core | T1ce and FLAIR MRI | segment |
| `nnunet-brats2024-men-rt` | Meningioma radiotherapy gross tumor volume | T1ce brain MRI | segment |
| `nnunet-brats2024-gli` | Post-treatment glioma and resection cavity | Four-sequence brain MRI | segment |
| `nnunet-brats2024-met` | Brain metastasis necrosis, edema and enhancing tumor | Four-sequence brain MRI | segment |
| `nnunet-wmh2017` | White matter hyperintensities | T1 and FLAIR brain MRI | segment |
| `nnunet-crossmoda2022-cet1` | Vestibular schwannoma and cochlea | Contrast-enhanced T1 MRI | segment |
| `nnunet-tom500` | Nine orbital muscles, nerve, fat and eyeball | T2w orbital MRI | segment |
| `nnunet-toothfairy2` | 42 jaw, sinus, canal, restoration and tooth structures | Dental CBCT | segment |
| `nnunet-pddca` | Nine head and neck radiotherapy organs at risk | Head and neck CT | segment |
| `nnunet-emidec` | Left ventricle, myocardium, infarction and no-reflow | Cardiac LGE MRI | segment |
| `nnunet-soft-tissue-sarcoma` | Extremity sarcoma mass and peritumoral edema | Extremity MRI | segment |
| `nnunet-msd-hippocampus` | Anterior and posterior hippocampus | Brain MRI | segment |
| `nnunet-acdc` | Right ventricle, myocardium and left ventricle cavity | Short-axis cine MRI | segment |
| `nnunet-aiib2023` | Pulmonary airway tree in fibrotic lung disease | Chest CT | segment |
| `nnunet-amos2022` | 15 abdominal organs | Abdominal CT or MRI | segment |
| `nnunet-atlas2022-stroke` | Chronic ischemic stroke lesions | T1 brain MRI | segment |
| `nnunet-atriaseg2018` | Left atrial cavity and wall | Cardiac LGE MRI | segment |
| `nnunet-autopet2023` | FDG-avid tumors (ResEnc-L) | Whole-body PET/CT | segment |
| `nnunet-brats2024-africa` | Glioma subregions (African cohort) | Four-sequence brain MRI | segment |
| `nnunet-brats2024-goat` | Brain tumor subregions across tumor types | Four-sequence brain MRI | segment |
| `nnunet-brats2024-ped` | Pediatric brain tumor subregions | Four-sequence brain MRI | segment |
| `nnunet-btcv` | 13 abdominal organs and major vessels | Abdominal CT | segment |
| `nnunet-care2025-whs` | Seven whole-heart chambers and great vessels | Cardiac CT or MRI | segment |
| `nnunet-chaos-mri` | Liver, kidneys and spleen | Abdominal MRI | segment |
| `nnunet-covid-19-20` | COVID-19 pulmonary abnormalities | Chest CT | segment |
| `nnunet-ctspine1k` | 25 individual vertebrae (C1-L6) | Spine or trunk CT | segment |
| `nnunet-curvas` | Pancreas, kidneys and liver | Abdominal CT | segment |
| `nnunet-duke-liver` | Liver across abdominal MRI series | Abdominal MRI | segment |
| `nnunet-enhance-pet-1-6k-ct` | 127 whole-body anatomical structures | Whole-body CT | segment |
| `nnunet-flare2022` | 13 abdominal organs (FLARE 2022) | Abdominal CT | segment |
| `nnunet-hanseg-ct` | 30 head and neck radiotherapy organs at risk | Head and neck CT | segment |
| `nnunet-kits2019` | Kidneys and renal tumors (KiTS19) | Contrast CT | segment |
| `nnunet-kits2021` | Kidneys, renal tumors and cysts (KiTS21) | Contrast CT | segment |
| `nnunet-mouse-tumor-ct` | Preclinical mouse tumors | Micro-CT | segment |
| `nnunet-mrbrains2018` | 10 brain tissue and lesion classes | Three-sequence brain MRI | segment |
| `nnunet-msd-braintumour` | Brain tumor subregions (MSD) | Four-sequence brain MRI | segment |
| `nnunet-msd-heart` | Left atrium | Cardiac MRI | segment |
| `nnunet-msd-spleen` | Spleen | Abdominal CT | segment |
| `nnunet-nih-pancreas-ct` | Pancreas (NIH Pancreas-CT) | Abdominal CT | segment |
| `nnunet-nsclc-radiomics` | Non-small cell lung cancer (NSCLC-Radiomics) | Chest CT | segment |
| `nnunet-promise12` | Whole prostate gland | T2 prostate MRI | segment |
| `nnunet-segthor` | Esophagus, heart, trachea and aorta OARs | Chest CT | segment |
| `nnunet-toothfairy3` | 77 jaw, sinus, canal, tooth and pulp structures | Dental CBCT | segment |
| `nnunet-upenn-gbm` | Glioblastoma subregions (unstripped) | Four-sequence brain MRI | segment |
| `nnunet-verse2019` | 25 individual vertebrae (VerSe 2019) | Spine CT | segment |
| `nnunet-verse2020` | 26 vertebrae, sacrum and coccyx (VerSe 2020) | Spine CT | segment |
| `nnunet-word` | 16 abdominal and pelvic organs | Abdominal CT | segment |
| `mrsegmentator` | Multi-organ MRI segmentation | MRI | segment |
| `siam` | Whole-head segmentation from any MRI contrast or CT | Head MRI, CT | segment |
| `siam-v4` | Whole-head tissue cascade (1 mm → 0.5 mm) and sub-region parcellation (SIAM v0.4) | Head MRI, CT | segment |
| `synthseg` | Brain segmentation and parcellation | Brain MRI, CT | segment |
| `medsam2` | Box-, point- or mask-prompted masks with propagation | NIfTI slices or volumes, frames | segment |
| `sam3` | Text-, box- or point-prompted image segmentation | 2D images, video frames | segment |
| `nninteractive` | Point-, box-, scribble- or lasso-prompted 3D masks | 3D CT, MRI, PET or microscopy | segment |
| `biomedparse-v2` | Text-prompted segmentation | 3D volumes, 2D images | segment |
| `swin-unetr` | 13 abdominal organs | Contrast CT | segment |
| `segresnet-renal-cect` | Renal arteries, veins, ureters, tumors and parenchyma | Arterial, venous and excretory CT | segment |
| `unest` | Kidney cortex, medulla and collecting system | Arterial or portal venous CT | segment |
| `flexray` | Radiograph anatomy | Radiographs | segment |
| `flexible-unet` | Surgical tools | Endoscopy frames | segment |
| `lung-nodule` | Lung nodule detection | Chest CT | vision |
| `merlin` | 2,048 CT features, optional spatial grids and 1,692 phenotype probabilities | Abdominal CT | vision |
| `merlin-five-year` | Five-year onset probabilities for six chronic diseases | Abdominal CT | vision |
| `merlin-text` | Radiology report text embeddings and CT-report similarity | Report text, optional `merlin` features | vision |
| `merlin-report` | Draft findings across 13 abdominal organ systems | Abdominal CT | vision |
| `radimagenet-*` | Radiology image features | 2D images | vision |
| `unigradicon` | Deformable 3D registration and label-map warping | CT or MRI pairs | vision |
| `multigradicon` | Deformable 3D registration across CT and MRI | CT and MRI pairs | vision |
| `measure` | 3D organ and lesion volumetry, diameters and clinical indices | CT, MRI or NIfTI mask | all |
| `compare-scans` | Organ and lesion volume change between a baseline and a follow-up scan | Two CT or MRI scans, or their masks | all |
| `segment-radiomics` | Extract radiomics for one or more segmented organs | CT | segment, vision |
| `mlxradiomics` | Radiomics features and voxel maps | Image and label mask | vision |
| `mlx-reason-ct` | CT reports and question answering | CT | generate |
| `reason-ct-tools` | Reason-CT with nodule detection and MedSAM2 masks | Chest CT | reason-tools |
| `mlx-generate-ctmr-ct`, `-mr`, `-mr-brain` | Synthetic CT and MRI | Label maps or anatomy | generate |
| `lesiondiffusion` | Synthetic CT lesions | CT and organ mask | generate |
| `fdg-pet-ct` | Synthetic FDG PET (weight-free) | CT and labels | generate |
| `medgemma-2` | MedGemma 2 E4B and 26B-A4B image-to-text | 2D images | [vlm](medvlm-bridge.md#medgemma-2) |
| `medgemma` | MedGemma 1 and 1.5 image-to-text | 2D images | [vlm](medvlm-bridge.md) |

Find the model packages in the [MedMLX organization](https://github.com/MedMLX).
`medgemma`, `medgemma-2`, `mrsegmentator` and `nnunet` require local weights.

### Memory

MedMLX runs one model at a time by default. `medmlx check` compares the estimated
peak for your run with available memory. A run can still start with less memory,
which can cause swapping or failure. The table lists each model's declared peak.

<!-- memory-table:start -->
| Model | Peak MLX memory |
| :--- | ---: |
| `merlin-report` | 16.0 GB |
| `mlx-reason-ct` | 12.5 GB |
| `siam-v4` | 9.9 GB |
| `nnunet-enhance-pet-1-6k-ct` | 9.2 GB |
| `siam` | 8.7 GB |
| `mlx-generate-ctmr-ct` | 8.6 GB |
| `synthseg` | 7.8 GB |
| `mlx-generate-ctmr-mr`, `nnunet-brats2021` | 7.5 GB |
| `nnunet-pancreas` | 7.2 GB |
| `mlx-generate-ctmr-mr-brain`, `nnunet-toothfairy3` | 7.0 GB |
| `medgemma-2` | 6.6 GB |
| `swin-unetr` | 6.3 GB |
| `nninteractive` | 6.2 GB |
| `nnunet-duke-liver` | 6.0 GB |
| `lung-nodule` | 5.9 GB |
| `nnunet-liver` | 5.6 GB |
| `lesiondiffusion` | 5.4 GB |
| `mlx-segment-ctmr` | 5.2 GB |
| `totalsegmentator` | 5.0 GB |
| `nnunet-autopet`, `nnunet-spider`, `nnunet-toothfairy2`, `nnunet-verse2020` | 4.8 GB |
| `nnunet-mama-mia` | 4.7 GB |
| `medgemma`, `nnunet-ctspine1k`, `nnunet-msd-spleen` | 4.5 GB |
| `nnunet-aortaseg2024`, `sam3` | 4.4 GB |
| `nnunet-lld-mmri`, `nnunet-msd-colon`, `nnunet-promise12` | 4.3 GB |
| `nnunet-amos2022`, `nnunet-crossmoda2022-cet1`, `nnunet-flare2022` | 4.2 GB |
| `nnunet-word` | 4.1 GB |
| `multigradicon`, `nnunet-curvas`, `nnunet-imagecas`, `nnunet-kits2023`, `nnunet-nih-pancreas-ct`, `unest`, `unigradicon` | 4.0 GB |
| `biomedparse-v2`, `nnunet-mrbrains2018`, `nnunet-verse2019` | 3.9 GB |
| `nnunet-adrenal-acc-ki67`, `nnunet-aiib2023`, `nnunet-cirrmri600`, `nnunet-kits2019`, `nnunet-kits2021`, `nnunet-lidc-idri`, `nnunet-nsclc-radiomics` | 3.7 GB |
| `mlx-segment-ct` | 3.6 GB |
| `nnunet-atm2022`, `nnunet-autopet2023`, `nnunet-brain-mets-lung-mri`, `nnunet-brats2024-men-rt`, `nnunet-fedbca`, `nnunet-mnms` | 3.5 GB |
| `nnunet-nci-isbi2013`, `nnunet-veela` | 3.4 GB |
| `nnunet-hepaticvessel`, `totalsegmentator-hip-implant`, `totalsegmentator-lung-nodules`, `totalsegmentator-ventricle-parts` | 3.3 GB |
| `nnunet-atlas2023-liver`, `nnunet-atriaseg2018`, `nnunet-brats2024-goat`, `nnunet-ribfrac`, `nnunet-topcow2024`, `totalsegmentator-body-mr` | 3.2 GB |
| `nnunet-btcv`, `nnunet-covid-19-20`, `nnunet-kipa2022`, `nnunet-mre-bowel`, `nnunet-trials2025-task3`, `totalsegmentator-abdominal-muscles` | 3.1 GB |
| `nnunet-atlas2022-stroke`, `nnunet-brats2024-ped`, `nnunet-care2025-whs`, `nnunet-msd-prostate`, `nnunet-segthor`, `totalsegmentator-headneck-bones-vessels`, `totalsegmentator-headneck-muscles` | 3.0 GB |
| `nnunet-tom500`, `totalsegmentator-cerebral-bleed`, `totalsegmentator-craniofacial-structures`, `totalsegmentator-oculomotor-muscles` | 2.9 GB |
| `nnunet-aeropath`, `nnunet-brats2024-gli`, `nnunet-pddca`, `nnunet-wmh2017`, `segresnet-renal-cect`, `totalsegmentator-head-muscles`, `totalsegmentator-lung-vessels`, `totalsegmentator-teeth` | 2.8 GB |
| `nnunet-panorama`, `totalsegmentator-liver-lesions`, `totalsegmentator-liver-segments` | 2.7 GB |
| `nnunet-msd-braintumour`, `totalsegmentator-kidney-cysts` | 2.6 GB |
| `totalsegmentator-head-glands-cavities`, `totalsegmentator-mr` | 2.5 GB |
| `musclemap`, `nnunet-isles2022`, `totalsegmentator-liver-lesions-mr`, `totalsegmentator-vertebrae-mr` | 2.4 GB |
| `nnunet-hanseg-ct`, `totalsegmentator-body`, `totalsegmentator-breasts`, `totalsegmentator-trunk-cavities`, `totalsegmentator-vertebrae-body` | 2.3 GB |
| `nnunet-parse2022`, `totalsegmentator-pleural-effusion` | 2.2 GB |
| `nnunet-chaos-mri`, `nnunet-emidec`, `nnunet-msd-heart` | 2.1 GB |
| `nnunet-brats2024-met`, `nnunet-msd-lung` | 2.0 GB |
| `merlin`, `merlin-five-year`, `nnunet-brats2024-africa`, `nnunet-mouse-tumor-ct` | 1.9 GB |
| `totalsegmentator-liver-segments-mr` | 1.8 GB |
| `nnunet-acdc`, `nnunet-upenn-gbm` | 1.7 GB |
| `nnunet-cc-tumor-heterogeneity` | 1.5 GB |
| `fdg-pet-ct`, `nnunet-soft-tissue-sarcoma` | 1.4 GB |
| `medsam2` | 1.3 GB |
| `flexray` | 1.2 GB |
| `nnunet-msd-hippocampus` | 0.8 GB |
| `flexible-unet`, `merlin-text` | 0.7 GB |
| `radimagenet-inceptionresnetv2` | 0.4 GB |
| `mlxradiomics`, `radimagenet-inceptionv3`, `radimagenet-resnet50` | 0.2 GB |
| `radimagenet-densenet121` | 0.1 GB |

Models without a declared peak (`compare-scans`, `measure`, `mrsegmentator`, `nnunet`, `reason-ct-tools`, `segment-radiomics`) record their measured peak after each run, and `medmlx describe` reports it.
<!-- memory-table:end -->

The MedGemma peaks above cover the smaller variants, so `medmlx check`
underestimates the 27B and 26B-A4B checkpoints:

| Model | Variant | Peak MLX memory |
| :--- | :--- | ---: |
| `medgemma` | 1.5 4B | 4.5 GB |
| `medgemma` | 27B | 18.0 GB |
| `medgemma-2` | E4B | 6.6 GB |
| `medgemma-2` | 26B-A4B | 16.9 GB |

`merlin-mlx` (included in `vision` and `all`) adds four abdominal CT and report models:

| Model | Input | Peak MLX memory |
| :--- | :--- | ---: |
| `merlin-report` | 224×224×160 CT, all 13 organ systems | 16.0 GB |
| `merlin` | 224×224×160 CT with a shared encoder | 1.9 GB |
| `merlin-five-year` | 224×224×160 CT with a shared encoder | 1.9 GB |
| `merlin-text` | Report text scored against CT features | 0.7 GB |

## Find a model

Find CT segmentation models that declare a liver label and support cohorts.
Use the returned IDs with `medmlx describe` and `medmlx run`.

```sh
medmlx models --task segmentation --modality CT --output-label liver --cohort
```

In Python, call `medmlx.list_models(task="segmentation", modality="CT", output_label="liver", cohort=True)`.
The `query` filter searches model names, IDs, packages, tasks, summaries and
declared output labels. Use `output_label` for a complete label name. Word order,
case and separators are ignored, so `left kidney` matches `kidney_left` and
excludes `kidney_cyst_left`. The `matched_labels` map gives label values and
names. It is empty for a text-only match. Models that determine labels from
prompts or local weights may have no declared labels.

`--modality CT` includes models that also need other scans. To narrow the
search to the scans on hand, pass one description per image. For example,
find renal models for a single arterial CT in Hounsfield units (HU).

```sh
medmlx models --query renal --available-inputs \
  '[{"modality":"CT","contrast":"enhanced","phase":"arterial","units":"HU"}]'
```

UNesT accepts one arterial or portal venous CT. Renal SegResNet needs arterial,
venous and excretory CT together. Each `input_requirements` entry describes one
alternative. All its images are required. Input filters skip models without
declared requirements.

With the `dicom` extra, [match scans in a DICOM folder](mcp.md#match-a-dicom-folder)
and its subfolders by study. This reads headers and suggests inputs without converting files.

```sh
medmlx models --dicom-dir scans --query renal
```

In Python, use `medmlx.list_models(dicom_series=medmlx.list_dicom_series("scans", recursive=True), query="renal")`.
Review the proposed series, then use `medmlx describe` for the full requirements
and `medmlx check` to check the arguments and converted files.

## Package options

Update the installed tool with `uv tool upgrade medmlx`. For a smaller installation, replace
`all` with a single group in the [install command](../README.md#install).

| Extra | Installs |
| :--- | :--- |
| `all` | All bundled runtimes (`segment`, `generate`, `vision`, `vlm`, `dicom` and `reason-tools`) |
| `segment` | Segmentation runtimes, including nnInteractive and SAM 3 video |
| `generate` | Reason-CT, NV-Generate, LesionDiffusion and FDG PET synthesis |
| `vision` | Merlin CT features and reports, uniGradICON registration, lung nodule detection, RadImageNet features and radiomics |
| `vlm` | MedGemma 1, 1.5 and 2 through [`med-vlm-mlx`](medvlm-bridge.md), with local weights |
| `reason-tools` | Reason-CT with lung nodule detection and MedSAM2 segmentation |
| `dicom` | SimpleITK, pydicom, highdicom and NiBabel for DICOM discovery, NIfTI conversion, grid checks and SEG export |
| `mcp` | The MCP server |

## Related guides

- [Detect and segment lung nodules with Reason-CT](reason-ct-tools.md)
- [Prepare a DICOM cohort](workflows.md#prepare-a-dicom-cohort) and [review segmentation masks](workflows.md#review-segmentation-masks)
- [Declare a model](declaring-models.md), [convert checkpoints](../conversion/README.md) or [use the shared core runtime](../packages/core/docs/technical.md)
