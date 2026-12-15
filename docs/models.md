# Models and memory

<img src="https://raw.githubusercontent.com/MedMLX/medmlx/main/docs/gallery.jpg" alt="Outputs across CT, simulated FDG PET, radiographs, endoscopy and MRI" width="100%">

[Image credits](https://medmlx.org/assets/hero/credits.html)

## Models

Run `medmlx models` to see which models are installed. Entries
marked [dev](#development-models) require the development version of MedMLX, nnU-Net or TotalSegmentator.

| Model ID | Task | Input | Extra |
| :--- | :--- | :--- | :--- |
| `musclemap` | 113 muscle and bone structures | MRI, CT | segment |
| `totalsegmentator` | Whole-body CT segmentation | CT | segment |
| `totalsegmentator-mr` | 50 whole-body structures in MRI | MRI | segment (dev) |
| `totalsegmentator-liver-segments` | Eight Couinaud liver segments (I–VIII) | CT | segment (dev) |
| `totalsegmentator-liver-segments-mr` | Eight Couinaud liver segments (I–VIII) | MRI | segment (dev) |
| `totalsegmentator-liver-lesions` | Liver lesions | CT | segment (dev) |
| `totalsegmentator-liver-lesions-mr` | Liver lesions | MRI | segment (dev) |
| `totalsegmentator-cerebral-bleed` | Intracerebral hemorrhage | Head CT | segment (dev) |
| `totalsegmentator-pleural-effusion` | Pleural and pericardial effusion | Chest CT | segment (dev) |
| `totalsegmentator-vertebrae-mr` | 25 individual vertebrae (C1–L5) and sacrum | Spine or whole-body MRI | segment (dev) |
| `totalsegmentator-kidney-cysts` | Left and right kidney cysts | Abdominal CT | segment (dev) |
| `totalsegmentator-trunk-cavities` | Abdominal and thoracic cavities, pericardium and mediastinum | CT | segment (dev) |
| `totalsegmentator-body` | Body trunk and extremities | CT | segment (dev) |
| `totalsegmentator-body-mr` | Body trunk and extremities | MRI | segment (dev) |
| `totalsegmentator-lung-vessels` | Pulmonary airways, airway walls, arteries and veins | Chest CT | segment (dev) |
| `totalsegmentator-lung-nodules` | Lungs and pulmonary nodules | Chest CT | segment (dev) |
| `totalsegmentator-head-glands-cavities` | 19 head glands, eyes, lenses, optic nerves, pharynx and palate | Head CT | segment (dev) |
| `totalsegmentator-head-muscles` | 11 masticatory, tongue and digastric muscles | Head CT | segment (dev) |
| `totalsegmentator-headneck-bones-vessels` | 12 laryngeal cartilages, hyoid, carotid arteries and jugular veins | Head and neck CT | segment (dev) |
| `totalsegmentator-headneck-muscles` | 23 neck, scalene, pharyngeal constrictor and prevertebral muscles | Head and neck CT | segment (dev) |
| `totalsegmentator-oculomotor-muscles` | 19 orbital extraocular muscles, eyeballs, optic nerves and skull | Head CT | segment (dev) |
| `totalsegmentator-craniofacial-structures` | Mandible, skull, sinuses and dental arches | Head CT | segment (dev) |
| `totalsegmentator-abdominal-muscles` | 22 abdominal, paraspinal and thoracic wall muscles | Trunk CT | segment (dev) |
| `totalsegmentator-ventricle-parts` | 12 lateral, third and fourth cerebral ventricle subparts | Head CT | segment (dev) |
| `totalsegmentator-hip-implant` | Hip implant | Pelvic CT | segment (dev) |
| `totalsegmentator-breasts` | Breast tissue | Chest CT | segment (dev) |
| `totalsegmentator-vertebrae-body` | Vertebral bodies and intervertebral discs | Spine CT | segment (dev) |
| `totalsegmentator-teeth` | 77 maxillofacial, individual FDI tooth and dental pulp structures | Head CT or CBCT | segment (dev) |
| `mlx-segment-ct`, `mlx-segment-ctmr` | Automatic and point-prompted segmentation (VISTA-3D) | CT, MRI | segment |
| `nnunet-liver`, `nnunet-pancreas`, `nnunet-autopet`, `nnunet-brats2021` | Organ and tumor segmentation (nnU-Net v2) | CT, PET/CT, brain MRI | segment |
| `nnunet-hepaticvessel` | Hepatic vessels and liver tumors | Portal venous CT | segment (dev) |
| `nnunet-veela` | Liver, hepatic veins and portal veins | Portal venous CT | segment (dev) |
| `nnunet-atlas2023-liver` | Liver and tumor in hepatocellular carcinoma | Contrast-enhanced T1 MRI | segment (dev) |
| `nnunet-aortaseg2024` | 23 aortic zones and arch, visceral and iliac branches | CTA | segment (dev) |
| `nnunet-panorama` | PDAC, peripancreatic vessels, pancreas and ducts | Contrast CT | segment (dev) |
| `nnunet-kits2023` | Kidneys, renal tumors and cysts | Contrast CT | segment (dev) |
| `nnunet-kipa2022` | Renal veins, kidneys, renal arteries and tumors | Renal CTA | segment (dev) |
| `nnunet-topcow2024` | 13 Circle of Willis cerebral artery segments | Brain CTA, MRA | segment (dev) |
| `nnunet-parse2022` | Pulmonary arterial tree | CTPA | segment (dev) |
| `nnunet-spider` | Lumbar vertebrae, intervertebral discs and spinal canal | Sagittal spine MRI | segment (dev) |
| `nnunet-mnms` | Left ventricle cavity, myocardium and right ventricle | Short-axis cine MRI | segment (dev) |
| `nnunet-imagecas` | Coronary arterial tree | Coronary CTA | segment (dev) |
| `nnunet-isles2022` | Ischemic stroke lesions | ADC and DWI brain MRI | segment (dev) |
| `nnunet-mama-mia` | Breast tumors | Three-phase breast DCE-MRI | segment (dev) |
| `nnunet-lidc-idri` | 3D lung nodules (>= 3 mm) | Chest CT | segment (dev) |
| `nnunet-msd-lung` | Non-small cell lung cancer tumors | Chest CT | segment (dev) |
| `nnunet-atm2022` | Pulmonary airway tree | Chest CT | segment (dev) |
| `nnunet-aeropath` | Lungs and airways | Chest CT | segment (dev) |
| `nnunet-ribfrac` | Rib fractures | Chest CT | segment (dev) |
| `nnunet-cirrmri600` | Cirrhotic and non-cirrhotic liver | T1 or T2 abdominal MRI | segment (dev) |
| `nnunet-lld-mmri` | Focal liver lesions | Abdominal MRI | segment (dev) |
| `nnunet-trials2025-task3` | Liver and liver lesions across phases | Abdominal CT | segment (dev) |
| `nnunet-mre-bowel` | 10 gastrointestinal tract structures | MR enterography | segment (dev) |
| `nnunet-msd-colon` | Primary colon cancer | Abdominal CT | segment (dev) |
| `nnunet-nci-isbi2013` | Prostate peripheral zone and central gland | T2 prostate MRI | segment (dev) |
| `nnunet-msd-prostate` | Prostate peripheral and transition zones | T2 and ADC MRI | segment (dev) |
| `nnunet-fedbca` | Bladder tumors | Pelvic MRI | segment (dev) |
| `nnunet-cc-tumor-heterogeneity` | Cervix and cervical tumors | Pelvic MRI | segment (dev) |
| `nnunet-adrenal-acc-ki67` | Adrenocortical carcinoma | Abdominal CT | segment (dev) |
| `nnunet-brain-mets-lung-mri` | Brain metastasis whole tumor and core | T1ce and FLAIR MRI | segment (dev) |
| `nnunet-brats2024-men-rt` | Meningioma radiotherapy gross tumor volume | T1ce brain MRI | segment (dev) |
| `nnunet-brats2024-gli` | Post-treatment glioma and resection cavity | Four-sequence brain MRI | segment (dev) |
| `nnunet-brats2024-met` | Brain metastasis necrosis, edema and enhancing tumor | Four-sequence brain MRI | segment (dev) |
| `nnunet-wmh2017` | White matter hyperintensities | T1 and FLAIR brain MRI | segment (dev) |
| `nnunet-crossmoda2022-cet1` | Vestibular schwannoma and cochlea | Contrast-enhanced T1 MRI | segment (dev) |
| `nnunet-tom500` | Nine orbital muscles, nerve, fat and eyeball | T2w orbital MRI | segment (dev) |
| `nnunet-toothfairy2` | 42 jaw, sinus, canal, restoration and tooth structures | Dental CBCT | segment (dev) |
| `nnunet-pddca` | Nine head and neck radiotherapy organs at risk | Head and neck CT | segment (dev) |
| `nnunet-emidec` | Left ventricle, myocardium, infarction and no-reflow | Cardiac LGE MRI | segment (dev) |
| `nnunet-soft-tissue-sarcoma` | Extremity sarcoma mass and peritumoral edema | Extremity MRI | segment (dev) |
| `nnunet-msd-hippocampus` | Anterior and posterior hippocampus | Brain MRI | segment (dev) |
| `nnunet-acdc` | Right ventricle, myocardium and left ventricle cavity | Short-axis cine MRI | segment (dev) |
| `nnunet-aiib2023` | Pulmonary airway tree in fibrotic lung disease | Chest CT | segment (dev) |
| `nnunet-amos2022` | 15 abdominal organs | Abdominal CT or MRI | segment (dev) |
| `nnunet-atlas2022-stroke` | Chronic ischemic stroke lesions | T1 brain MRI | segment (dev) |
| `nnunet-atriaseg2018` | Left atrial cavity and wall | Cardiac LGE MRI | segment (dev) |
| `nnunet-autopet2023` | FDG-avid tumors (ResEnc-L) | Whole-body PET/CT | segment (dev) |
| `nnunet-brats2024-africa` | Glioma subregions (African cohort) | Four-sequence brain MRI | segment (dev) |
| `nnunet-brats2024-goat` | Brain tumor subregions across tumor types | Four-sequence brain MRI | segment (dev) |
| `nnunet-brats2024-ped` | Pediatric brain tumor subregions | Four-sequence brain MRI | segment (dev) |
| `nnunet-btcv` | 13 abdominal organs and major vessels | Abdominal CT | segment (dev) |
| `nnunet-care2025-whs` | Seven whole-heart chambers and great vessels | Cardiac CT or MRI | segment (dev) |
| `nnunet-chaos-mri` | Liver, kidneys and spleen | Abdominal MRI | segment (dev) |
| `nnunet-covid-19-20` | COVID-19 pulmonary abnormalities | Chest CT | segment (dev) |
| `nnunet-ctspine1k` | 25 individual vertebrae (C1-L6) | Spine or trunk CT | segment (dev) |
| `nnunet-curvas` | Pancreas, kidneys and liver | Abdominal CT | segment (dev) |
| `nnunet-duke-liver` | Liver across abdominal MRI series | Abdominal MRI | segment (dev) |
| `nnunet-enhance-pet-1-6k-ct` | 127 whole-body anatomical structures | Whole-body CT | segment (dev) |
| `nnunet-flare2022` | 13 abdominal organs (FLARE 2022) | Abdominal CT | segment (dev) |
| `nnunet-hanseg-ct` | 30 head and neck radiotherapy organs at risk | Head and neck CT | segment (dev) |
| `nnunet-kits2019` | Kidneys and renal tumors (KiTS19) | Contrast CT | segment (dev) |
| `nnunet-kits2021` | Kidneys, renal tumors and cysts (KiTS21) | Contrast CT | segment (dev) |
| `nnunet-mouse-tumor-ct` | Preclinical mouse tumors | Micro-CT | segment (dev) |
| `nnunet-mrbrains2018` | 10 brain tissue and lesion classes | Three-sequence brain MRI | segment (dev) |
| `nnunet-msd-braintumour` | Brain tumor subregions (MSD) | Four-sequence brain MRI | segment (dev) |
| `nnunet-msd-heart` | Left atrium | Cardiac MRI | segment (dev) |
| `nnunet-msd-spleen` | Spleen | Abdominal CT | segment (dev) |
| `nnunet-nih-pancreas-ct` | Pancreas (NIH Pancreas-CT) | Abdominal CT | segment (dev) |
| `nnunet-nsclc-radiomics` | Non-small cell lung cancer (NSCLC-Radiomics) | Chest CT | segment (dev) |
| `nnunet-promise12` | Whole prostate gland | T2 prostate MRI | segment (dev) |
| `nnunet-segthor` | Esophagus, heart, trachea and aorta OARs | Chest CT | segment (dev) |
| `nnunet-toothfairy3` | 77 jaw, sinus, canal, tooth and pulp structures | Dental CBCT | segment (dev) |
| `nnunet-upenn-gbm` | Glioblastoma subregions (unstripped) | Four-sequence brain MRI | segment (dev) |
| `nnunet-verse2019` | 25 individual vertebrae (VerSe 2019) | Spine CT | segment (dev) |
| `nnunet-verse2020` | 28 vertebrae, sacrum and coccyx (VerSe 2020) | Spine CT | segment (dev) |
| `nnunet-word` | 16 abdominal and pelvic organs | Abdominal CT | segment (dev) |
| `mrsegmentator` | Multi-organ MRI segmentation | MRI | segment |
| `siam` | Whole-head segmentation from any MRI contrast or CT | Head MRI, CT | segment |
| `siam-v4` | Whole-head tissue cascade (1 mm → 0.5 mm) and sub-region parcellation (SIAM v0.4) | Head MRI, CT | segment (dev) |
| `synthseg` | Brain segmentation and parcellation | Brain MRI, CT | segment |
| `medsam2` | Box-, point- or mask-prompted masks with propagation | NIfTI slices or volumes, frames | segment |
| `sam3` | Text-, box- or point-prompted image segmentation | 2D images, video frames | segment |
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
| `segment-radiomics` | Extract radiomics for one or more segmented organs | CT | segment, vision (dev) |
| `mlxradiomics` | Radiomics features and voxel maps | Image and label mask | vision |
| `mlx-reason-ct` | CT reports and question answering | CT | generate |
| `reason-ct-tools` | Reason-CT with nodule detection and MedSAM2 masks | Chest CT | reason-tools |
| `mlx-generate-ctmr-ct`, `-mr`, `-mr-brain` | Synthetic CT and MRI | Label maps or anatomy | generate |
| `lesiondiffusion` | Synthetic CT lesions | CT and organ mask | generate |
| `fdg-pet-ct` | Synthetic FDG PET (weight-free) | CT and labels | generate |
| `medgemma-2` | MedGemma 2 E4B and 26B-A4B image-to-text | 2D images | [med-vlm-mlx](medvlm-bridge.md#medgemma-2) |
| `medgemma` | MedGemma 1 and 1.5 image-to-text | 2D images | [med-vlm-mlx](medvlm-bridge.md) |

Find the model packages in the [MedMLX organization](https://github.com/MedMLX).
`medgemma`, `medgemma-2` and `mrsegmentator` require local weights.

### Memory

MedMLX runs one model at a time by default. `medmlx check` compares the estimated
peak for your run with available memory. A run can still start with less memory,
which can cause swapping or failure. The table lists each model's declared peak.

<!-- memory-table:start -->
| Model | Peak MLX memory |
| :--- | ---: |
| `siam` | 16.0 GB |
| `nnunet-pancreas` | 14.5 GB |
| `mlx-reason-ct` | 12.5 GB |
| `mlx-generate-ctmr-ct`, `synthseg` | 11.6 GB |
| `mlx-segment-ctmr` | 11.0 GB |
| `mlx-generate-ctmr-mr`, `mlx-generate-ctmr-mr-brain` | 8.7 GB |
| `nnunet-brats2021`, `swin-unetr` | 7.5 GB |
| `unest` | 7.3 GB |
| `lung-nodule`, `mlx-segment-ct` | 6.0 GB |
| `nnunet-liver` | 5.6 GB |
| `sam3` | 5.4 GB |
| `lesiondiffusion` | 5.2 GB |
| `totalsegmentator` | 5.0 GB |
| `nnunet-autopet` | 4.8 GB |
| `segresnet-renal-cect` | 4.1 GB |
| `biomedparse-v2` | 3.9 GB |
| `fdg-pet-ct` | 2.8 GB |
| `musclemap` | 2.4 GB |
| `medsam2` | 1.3 GB |
| `flexray` | 1.2 GB |
| `radimagenet-inceptionresnetv2` | 0.5 GB |
| `flexible-unet` | 0.3 GB |
| `mlxradiomics`, `radimagenet-densenet121`, `radimagenet-inceptionv3`, `radimagenet-resnet50` | 0.2 GB |

Models without a declared peak (`mrsegmentator`, `nnunet`, `reason-ct-tools`, `segment-radiomics`) record their measured peak after each run, and `medmlx describe` reports it.
<!-- memory-table:end -->

Installing `med-vlm-mlx>=0.5.0` adds two models to the registry. The declared
peaks depend on the variant.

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

#### Development models

The [nnU-Net](https://github.com/MedMLX/nnunet-mlx/tree/dev) and
[TotalSegmentator](https://github.com/MedMLX/totalsegmentator-mlx/tree/dev)
development branches report these measurements for models added after `nnunet-mlx` 0.11.0
and `totalsegmentator-mlx` 0.4.2.

| Model | Input | Peak MLX memory |
| :--- | :--- | ---: |
| `siam-v4` | 192×192×160 T1 MRI, one fold, 0.5 mm `Head_P2` stage | 9.9 GB |
| `nnunet-enhance-pet-1-6k-ct` | 128×128×96 torso CT crop | 9.2 GB |
| `nnunet-toothfairy3` | 36×36×16 jaw CT crop (73×73×48 mm) | 7.0 GB |
| `nnunet-duke-liver` | 256×256×72 abdominal MRI | 6.0 GB |
| `nnunet-spider` | 200×200×32 lumbar MRI slab | 4.8 GB |
| `nnunet-toothfairy2` | 40×40×18 jaw CT crop (82×82×54 mm) | 4.8 GB |
| `nnunet-verse2020` | 256×256×99 spine CT crop | 4.8 GB |
| `nnunet-mama-mia` | 256×200×48 three-channel MRI | 4.7 GB |
| `nnunet-ctspine1k` | 256×256×99 spine CT crop | 4.5 GB |
| `nnunet-msd-spleen` | 256×256×99 abdominal CT crop | 4.5 GB |
| `nnunet-aortaseg2024` | 512×512×99 abdominal CT | 4.4 GB |
| `nnunet-lld-mmri` | 320×260×72 abdominal MRI | 4.4 GB |
| `nnunet-msd-colon` | 512×512×99 abdominal CT | 4.3 GB |
| `nnunet-promise12` | 256×256×28 pelvic MRI | 4.3 GB |
| `nnunet-amos2022` | 256×256×99 abdominal CT crop | 4.2 GB |
| `nnunet-crossmoda2022-cet1` | 240×240×155 brain T1ce MRI | 4.2 GB |
| `nnunet-flare2022` | 256×256×99 abdominal CT crop | 4.2 GB |
| `nnunet-kits2023` | 512×512×99 abdominal CT | 4.1 GB |
| `nnunet-word` | 256×256×99 abdominal CT crop | 4.1 GB |
| `nnunet-curvas` | 256×256×99 abdominal CT crop | 4.0 GB |
| `nnunet-imagecas` | 112×100×88 cardiac CT | 4.0 GB |
| `nnunet-nih-pancreas-ct` | 256×256×99 abdominal CT crop | 4.0 GB |
| `nnunet-mrbrains2018` | 192×192×128 three-sequence brain MRI | 3.9 GB |
| `nnunet-verse2019` | 256×256×99 spine CT crop | 3.9 GB |
| `nnunet-adrenal-acc-ki67` | 512×512×99 abdominal CT | 3.7 GB |
| `nnunet-aiib2023` | 140×120×100 chest CT crop | 3.7 GB |
| `nnunet-cirrmri600` | 320×260×72 abdominal MRI | 3.7 GB |
| `nnunet-kits2019` | 256×256×99 abdominal CT crop | 3.7 GB |
| `nnunet-kits2021` | 256×256×99 abdominal CT crop | 3.7 GB |
| `nnunet-lidc-idri` | 240×200×170 chest CT | 3.7 GB |
| `nnunet-nsclc-radiomics` | 160×140×120 chest CT crop | 3.7 GB |
| `nnunet-brain-mets-lung-mri` | 240×240×155 two-channel brain MRI | 3.6 GB |
| `nnunet-atm2022` | 240×200×170 chest CT | 3.5 GB |
| `nnunet-autopet2023` | 160×160×100 PET/CT crop | 3.5 GB |
| `nnunet-brats2024-men-rt` | 240×240×155 brain T1ce MRI | 3.5 GB |
| `nnunet-fedbca` | 256×256×28 pelvic MRI | 3.5 GB |
| `nnunet-mnms` | 256×256×24 short-axis MRI | 3.5 GB |
| `nnunet-nci-isbi2013` | 256×256×28 pelvic MRI | 3.4 GB |
| `nnunet-veela` | 512×512×46 portal venous CT | 3.4 GB |
| `nnunet-hepaticvessel` | 512×512×46 portal venous CT | 3.3 GB |
| `totalsegmentator-hip-implant` | 180×160×110 pelvic CT crop | 3.3 GB |
| `totalsegmentator-lung-nodules` | 160×140×120 chest CT crop | 3.3 GB |
| `totalsegmentator-ventricle-parts` | 144×144×96 head/neck CT crop | 3.3 GB |
| `nnunet-atlas2023-liver` | 320×260×72 contrast-enhanced T1 MRI | 3.2 GB |
| `nnunet-atriaseg2018` | 128×128×20 cardiac MRI crop | 3.2 GB |
| `nnunet-brats2024-goat` | 192×192×128 four-sequence brain MRI | 3.2 GB |
| `nnunet-ribfrac` | 240×200×170 chest CT | 3.2 GB |
| `nnunet-topcow2024` | 112×112×72 brain ROI MRI | 3.2 GB |
| `totalsegmentator-body-mr` | 256×256×72 abdominal MRI | 3.2 GB |
| `nnunet-btcv` | 256×256×99 abdominal CT crop | 3.1 GB |
| `nnunet-covid-19-20` | 160×140×120 chest CT crop | 3.1 GB |
| `nnunet-kipa2022` | 256×180×50 renal CTA crop | 3.1 GB |
| `nnunet-mre-bowel` | 320×260×72 abdominal MRI | 3.1 GB |
| `nnunet-msd-prostate` | 256×256×28 two-channel pelvic MRI | 3.1 GB |
| `nnunet-trials2025-task3` | 512×512×99 abdominal CT | 3.1 GB |
| `totalsegmentator-abdominal-muscles` | 256×256×99 abdominal CT crop | 3.1 GB |
| `nnunet-atlas2022-stroke` | 192×192×128 brain T1 MRI | 3.0 GB |
| `nnunet-brats2024-ped` | 192×192×128 four-sequence brain MRI | 3.0 GB |
| `nnunet-care2025-whs` | 112×100×88 cardiac CT | 3.0 GB |
| `nnunet-segthor` | 160×140×120 chest CT crop | 3.0 GB |
| `totalsegmentator-headneck-bones-vessels` | 144×144×96 head/neck CT crop | 3.0 GB |
| `totalsegmentator-headneck-muscles` | 144×144×96 head/neck CT crop | 3.0 GB |
| `nnunet-tom500` | 100×80×48 orbital MRI slab | 2.9 GB |
| `totalsegmentator-cerebral-bleed` | 140×140×84 head CT crop | 2.9 GB |
| `totalsegmentator-craniofacial-structures` | 144×144×96 head/neck CT crop | 2.9 GB |
| `totalsegmentator-oculomotor-muscles` | 144×144×96 head/neck CT crop | 2.9 GB |
| `nnunet-aeropath` | 240×200×170 chest CT | 2.8 GB |
| `nnunet-brats2024-gli` | 240×240×155 four-sequence brain MRI | 2.8 GB |
| `nnunet-pddca` | 120×120×60 head and neck CT crop | 2.8 GB |
| `nnunet-wmh2017` | 240×240×155 two-channel brain MRI | 2.8 GB |
| `totalsegmentator-head-muscles` | 144×144×96 head/neck CT crop | 2.8 GB |
| `totalsegmentator-lung-vessels` | 160×140×120 chest CT crop | 2.8 GB |
| `totalsegmentator-teeth` | 144×144×96 head/neck CT crop | 2.8 GB |
| `nnunet-panorama` | 512×512×99 abdominal CT | 2.7 GB |
| `totalsegmentator-liver-lesions` | 512×512×99 abdominal CT | 2.7 GB |
| `totalsegmentator-liver-segments` | 512×512×99 abdominal CT | 2.7 GB |
| `nnunet-msd-braintumour` | 192×192×128 four-sequence brain MRI | 2.6 GB |
| `totalsegmentator-kidney-cysts` | 512×512×99 abdominal CT | 2.6 GB |
| `totalsegmentator-head-glands-cavities` | 144×144×96 head/neck CT crop | 2.5 GB |
| `totalsegmentator-mr` | 320×260×72 abdominal MRI | 2.5 GB |
| `nnunet-isles2022` | 240×240×155 two-channel brain MRI | 2.4 GB |
| `totalsegmentator-liver-lesions-mr` | 320×260×72 abdominal MRI | 2.4 GB |
| `totalsegmentator-vertebrae-mr` | 320×260×72 abdominal MRI | 2.4 GB |
| `nnunet-hanseg-ct` | 120×120×60 head and neck CT crop | 2.3 GB |
| `totalsegmentator-body` | 256×256×99 abdominal CT crop | 2.3 GB |
| `totalsegmentator-breasts` | 160×140×120 chest CT crop | 2.3 GB |
| `totalsegmentator-trunk-cavities` | 512×512×99 abdominal CT | 2.3 GB |
| `totalsegmentator-vertebrae-body` | 256×256×99 abdominal CT crop | 2.3 GB |
| `nnunet-parse2022` | 240×200×170 chest CT | 2.2 GB |
| `totalsegmentator-pleural-effusion` | 240×200×170 chest CT | 2.2 GB |
| `nnunet-chaos-mri` | 256×256×72 abdominal MRI | 2.1 GB |
| `nnunet-emidec` | 256×256×16 cardiac MRI slab | 2.1 GB |
| `nnunet-msd-heart` | 256×256×16 cardiac MRI slab | 2.1 GB |
| `nnunet-brats2024-met` | 240×240×155 four-sequence brain MRI | 2.0 GB |
| `nnunet-msd-lung` | 240×200×170 chest CT | 2.0 GB |
| `nnunet-brats2024-africa` | 192×192×128 four-sequence brain MRI | 1.9 GB |
| `nnunet-mouse-tumor-ct` | 128×128×96 micro-CT crop (0.21 mm) | 1.9 GB |
| `totalsegmentator-liver-segments-mr` | 320×260×72 abdominal MRI | 1.8 GB |
| `nnunet-acdc` | 256×256×16 cardiac MRI slab | 1.7 GB |
| `nnunet-upenn-gbm` | 192×192×128 four-sequence brain MRI | 1.7 GB |
| `nnunet-cc-tumor-heterogeneity` | 256×256×28 pelvic MRI | 1.5 GB |
| `nnunet-soft-tissue-sarcoma` | 192×160×48 MRI slab | 1.4 GB |
| `nnunet-msd-hippocampus` | 64×64×48 hippocampus MRI crop | 0.8 GB |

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
by study. This reads headers and suggests inputs without converting files.

```sh
medmlx models --dicom-dir scans --query renal
```

In Python, use `medmlx.list_models(dicom_series=medmlx.list_dicom_series("scans"), query="renal")`.
Review the proposed series, then use `medmlx describe` for the full requirements
and `medmlx check` to check the arguments and converted files.

## Package options

Update the installed tool with `uv tool upgrade medmlx`. For a smaller installation, replace
`all` with a single group in the [install command](../README.md#install).

| Extra | Installs |
| :--- | :--- |
| `all` | All bundled runtimes (`segment`, `generate`, `vision`, `dicom` and `reason-tools`) |
| `segment` | Segmentation runtimes, including SAM 3 video |
| `generate` | Reason-CT, NV-Generate, LesionDiffusion and FDG PET synthesis |
| `vision` | Merlin CT features and reports, lung nodule detection, RadImageNet features and radiomics |
| `reason-tools` | Reason-CT with lung nodule detection and MedSAM2 segmentation |
| `dicom` | SimpleITK, pydicom and NiBabel for DICOM discovery, NIfTI conversion and grid checks |
| `mcp` | The MCP server |

To run MedGemma 1, 1.5 or 2, install [`med-vlm-mlx`](medvlm-bridge.md)
separately alongside `medmlx[mcp]` and supply local weights.

## Related guides

- [Detect and segment lung nodules with Reason-CT](reason-ct-tools.md)
- [Prepare a DICOM cohort](workflows.md#prepare-a-dicom-cohort) and [review segmentation masks](workflows.md#review-segmentation-masks)
- [Declare a model](declaring-models.md), [convert checkpoints](../conversion/README.md) or [use the shared core runtime](../packages/core/docs/technical.md)
