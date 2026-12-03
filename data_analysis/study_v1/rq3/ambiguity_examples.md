# RQ3: 20 disagreement examples for hand checking

Auto-selected (seed 11) from the dissent-level classification (`tables/dissent_level.csv`), round-robin over criteria.
The class is the rule's output, not a correctness judgement (there are no gold labels). `J` is the character Jaccard
between the dissenter's matched evidence and the plurality model it overlaps most with. Please mark whether the class
describes what you see: ambiguity = the same text is read differently; unreliability = they cite different evidence.

## Ambiguity (primary rule J >= 0.5; examples marked [borderline] have 0.3 <= J < 0.5 and are labelled unreliability by the primary rule, shown to fill the quota)

### 1. [ambiguity] PMID 41362151, criterion_2: Kimi K3.1 Pro says false, majority says true (pattern 4-2)

- All verdicts: Opus 5.5: true; GPT-6.2-sol: true; Gemini 4-carbon: true; DeepSeek v4.1 Flash: true; Qwen 3.8 Max: false; Kimi K3.1 Pro: false
- J = 1.000
- Dissenter (Kimi K3.1 Pro) reason: The study focuses on hypertension-related risk of a composite ADRD outcome rather than AD-specific diagnosis, treatment, biomarkers, or pathology; Alzheimer’s disease is only one of several diagnoses included in the outcome.
  - quote: "The primary outcome was a new ADRD diagnosis using validated ICD‐9/10 codes."
  - quote: "Our study aimed to examine how variations in HTN control (aTRH vs. controlled HTN) and the use of antihypertensive medications influence the risk of developing ADRD."
- Majority model (Opus 5.5) reason: The study's primary outcome is incident Alzheimer's disease and related dementias (ADRD), with Alzheimer's disease listed first among the outcome subtypes, in an at-risk hypertensive population. ADRD risk in at-risk patients is the central focus. The outcome is a composite that also includes vascular, Lewy body and other deme...
  - quote: "The primary outcome was a new ADRD diagnosis using validated ICD‐9/10 codes."
  - quote: "ADRD was captured using ICD9/10 diagnosis codes and included Alzheimer’s disease, vascular dementia, Lewy body dementia, memory loss, dementia, and other dementias using codes that have been previously validated"
- Rule correct? (y/n, note): 

### 2. [ambiguity] PMID 30244311, criterion_3: DeepSeek v4.1 Flash says false, majority says true (pattern 4-2)

- All verdicts: Opus 5.5: false; GPT-6.2-sol: true; Gemini 4-carbon: true; DeepSeek v4.1 Flash: false; Qwen 3.8 Max: true; Kimi K3.1 Pro: true
- J = 0.760
- Dissenter (DeepSeek v4.1 Flash) reason: The human study comprises two separate post-mortem cohorts with 20 participants in study 1 and 41 participants in study 2; neither individual cohort reaches n >= 50, and the authors explicitly note small sample sizes as a major limitation.
  - quote: "Post-mortem brain tissue samples from the superior parietal gyrus of individuals with sAD (n = 10) and healthy controls (n = 10), obtained from the Netherlands Brain Bank, were stored at − 80 °C pending biochemical analysis."
  - quote: "Post-mortem brain samples from temporal cortex of patients with sAD (n = 9), fAD (n = 10), CU-AP (n = 13) and healthy controls (n = 9) were obtained from the Queen Square Brain Bank, UCL Institute of Neurology, London, UK."
- Majority model (GPT-6.2-sol) reason: The two human post-mortem cohorts included 20 and 41 individuals, for a combined sample size of 61.
  - quote: "Post-mortem brain tissue samples from the superior parietal gyrus of individuals with sAD (n = 10) and healthy controls (n = 10), obtained from the Netherlands Brain Bank, were stored at − 80 °C pending biochemical analysis."
  - quote: "Post-mortem brain samples from temporal cortex of patients with sAD (n = 9), fAD (n = 10), CU-AP (n = 13) and healthy controls (n = 9) were obtained from the Queen Square Brain Bank, UCL Institute of Neurology, London, UK."
- Rule correct? (y/n, note): 

### 3. [ambiguity] PMID 36175825, criterion_6: Opus 5.5 says true, majority says false (pattern 5-1)

- All verdicts: Opus 5.5: true; GPT-6.2-sol: false; Gemini 4-carbon: false; DeepSeek v4.1 Flash: false; Qwen 3.8 Max: false; Kimi K3.1 Pro: false
- J = 1.000
- Dissenter (Opus 5.5) reason: The study measured serum glucose, cholesterol and insulin in 5xFAD mice at baseline and after each diet period, and compared them across diet groups as reported outcomes. This is a borderline call: the serum values mainly serve to rule out metabolic confounding, and no change was found, but they are measured and analyzed from...
  - quote: "Serum glucose and cholesterol levels were determined using the commercially available reagents Glucose LS and Cholesterol LS (LABKIT Chemelex SA), respectively."
  - quote: "Serum insulin concentration was measured using the mouse insulin ELISA kit (EMD Millipore Corporation)."
- Majority model (Qwen 3.8 Max) reason: The study measures serum glucose, cholesterol, and insulin, but these are assessed as metabolic/diet-related parameters rather than blood-based biomarkers analyzed in relation to Alzheimer's disease status, risk, or progression.
  - quote: "Serum glucose and cholesterol levels were determined using the commercially available reagents Glucose LS and Cholesterol LS (LABKIT Chemelex SA), respectively."
  - quote: "Serum insulin concentration was measured using the mouse insulin ELISA kit (EMD Millipore Corporation)."
- Rule correct? (y/n, note): 

### 4. [ambiguity] PMID 34362322, criterion_2: Opus 5.5 says true, majority says false (pattern 4-2)

- All verdicts: Opus 5.5: true; GPT-6.2-sol: false; Gemini 4-carbon: false; DeepSeek v4.1 Flash: false; Qwen 3.8 Max: true; Kimi K3.1 Pro: false
- J = 0.507; dissenter's repeated draws (RQ2 L1): unanimous
- Dissenter (Opus 5.5) reason: The case centres on a patient diagnosed with possible Alzheimer's disease, and a key contribution is interpreting AD-specific CSF biomarkers (Aβ42, amyloid ratio, tau) as distorted by spinal cord compression. This is borderline, because the primary pathology is a plasmacytoma, but AD diagnosis and AD biomarkers are central to...
  - quote: "This case is unique as we demonstrate that spinal cord compression by plasmacytoma can lead to abnormal CSF levels of several known pathology markers for Alzheimer's disease and neuronal damage."
  - quote: "A diagnosis of possible AD was confirmed using findings of degenerative changes on brain CT, clinical status, and pathological electroencephalography."
- Majority model (DeepSeek v4.1 Flash) reason: The case report primarily focuses on plasmacytoma causing spinal cord compression and confusion; Alzheimer's disease is considered as a possible comorbid diagnosis and AD CSF markers are discussed as secondary findings related to disturbed CSF circulation, not as the main focus.
  - quote: "He underwent neurological evaluation for dementia and was eventually diagnosed with possible Alzheimer’s disease and a malignant plasmacytoma causing spinal cord compression."
  - quote: "Our case is the first case that include analysis of CSF levels of common AD markers in a patient with spinal cord compressing plasmacytoma."
- Rule correct? (y/n, note): 

### 5. [borderline] PMID 36966344, criterion_5: Qwen 3.8 Max says false, majority says true (pattern 5-1)

- All verdicts: Opus 5.5: true; GPT-6.2-sol: true; Gemini 4-carbon: true; DeepSeek v4.1 Flash: true; Qwen 3.8 Max: false; Kimi K3.1 Pro: true
- J = 0.499; dissenter's repeated draws (RQ2 L1): unanimous
- Dissenter (Qwen 3.8 Max) reason: The paper discusses in vivo analysis of human astrocytes transplanted into chimeric AD model mice, indicating animal models are involved rather than human data only.
  - quote: "These limitations can be partially overcome by next-generation approaches based on analyzing human astrocytes in vivo, transplanted into the brain of chimeric AD model mice."
- Majority model (DeepSeek v4.1 Flash) reason: This is a review of human iPSC-derived astrocyte models; no animal experiments are performed or reported. Mouse chimeras are mentioned only as future/complementary next-generation approaches, so the study itself is not an animal-model study.
  - quote: "We summarize recent studies in 2D and 3D cultures that provide essential clues on the impact of human astrocytes on AD and propose potential astrocyte-targeting therapeutics."
  - quote: "These limitations can be partially overcome by next-generation approaches based on analyzing human astrocytes in vivo, transplanted into the brain of chimeric AD model mice."
- Rule correct? (y/n, note): 

### 6. [borderline] PMID 38960679, criterion_3: Gemini 4-carbon says true, majority says false (pattern 5-1)

- All verdicts: Opus 5.5: false; GPT-6.2-sol: false; Gemini 4-carbon: true; DeepSeek v4.1 Flash: false; Qwen 3.8 Max: false; Kimi K3.1 Pro: false
- J = 0.496
- Dissenter (Gemini 4-carbon) reason: This human neuroimaging study includes a total of 497 human participants (n >= 50), consisting of 486 subjects from the ADNI dataset used for model training and validation, plus 11 healthy subjects scanned for repeatability and reproducibility evaluation.
  - quote: "The T1WI and brain mask pairs in 486 subjects were used as training data for training of the deep learning segmentation models."
  - quote: "We utilized 486 T1WIs provided by the Alzheimer’s disease neuroimaging initiative (ADNI) and prepared corresponding brain subregion masks for each T1WI."
- Majority model (Qwen 3.8 Max) reason: The human participants used for the study's repeatability/reproducibility evaluation numbered 11, which is below the threshold of 50; the 486 ADNI subjects were used as training data rather than the evaluated human sample.
  - quote: "Eleven healthy subjects (six men and five women) with a mean age of 36.5 ± 11.4 years (range, 23–56 years) were included in our study."
  - quote: "The brain 3D-T1WI scan–rescan data of the 11 healthy subjects were obtained using three MRI scanners for evaluating the repeatability and reproducibility."
- Rule correct? (y/n, note): 

### 7. [borderline] PMID 33008321, criterion_4: Kimi K3.1 Pro says true, majority says false (pattern 5-1)

- All verdicts: Opus 5.5: false; GPT-6.2-sol: false; Gemini 4-carbon: false; DeepSeek v4.1 Flash: false; Qwen 3.8 Max: false; Kimi K3.1 Pro: true
- J = 0.468
- Dissenter (Kimi K3.1 Pro) reason: Amyloid and tau are recurrent, integral protein biomarkers: they were measured by PET, used to define the AD continuum cohorts, and correlated with radiality to validate its relationship to AD pathology, although radiality itself is the study's proposed imaging marker.
  - quote: "We then evaluated the cortical thickness (CTh), mean diffusivity (MD), which are conventional AD magnetic resonance imaging (MRI) biomarkers, and the amount of accumulated amyloid and tau using positron emission tomography (PET)."
  - quote: "To assess the AD continuum, amyloid-negative CN and amyloid-positive EMCI, LMCI, and AD subjects were selected."
- Majority model (Qwen 3.8 Max) reason: The study's central biomarker focus is the DTI-derived imaging measure radiality, while amyloid and tau PET are used as comparative or validating biomarkers rather than the primary recurrent biomarker focus.
  - quote: "We propose a diffusion tensor imaging (DTI) measure, “radiality”, as an early AD biomarker."
  - quote: "We then evaluated the cortical thickness (CTh), mean diffusivity (MD), which are conventional AD magnetic resonance imaging (MRI) biomarkers, and the amount of accumulated amyloid and tau using positron emission tomography (PET)."
- Rule correct? (y/n, note): 

### 8. [borderline] PMID 37694365, criterion_4: Opus 5.5 says false, majority says true (pattern 5-1)

- All verdicts: Opus 5.5: false; GPT-6.2-sol: true; Gemini 4-carbon: true; DeepSeek v4.1 Flash: true; Qwen 3.8 Max: true; Kimi K3.1 Pro: true
- J = 0.466
- Dissenter (Opus 5.5) reason: The biomarkers are mainly structural neuroimaging measures: hippocampal volume, cortical gray matter volume and white matter hyperintensity volume. Tau PET is the only protein-related marker. It is one of four mediators, it is measured by imaging, and it was not a significant mediator, so a protein focus is not central.
  - quote: "We tested whether the relationships between education (continuous, years) and cognitive function (memory, executive functioning, and language composites) were mediated by neuroimaging biomarkers (hippocampal volumes, cortical gray matter volumes, meta-temporal tau PET standard..."
  - quote: "Hippocampal volumes and white matter hyperintensities partially mediated the relationships between education and cognitive function across all domains (6.43% to 15.72% mediated)."
- Majority model (Gemini 4-carbon) reason: Tau protein pathology (measured via tau PET imaging) is one of the four primary biomarkers centrally and recurrently evaluated as a mediator throughout the study.
  - quote: "We tested whether the relationships between education (continuous, years) and cognitive function (memory, executive functioning, and language composites) were mediated by neuroimaging biomarkers (hippocampal volumes, cortical gray matter volumes, meta-temporal tau PET standard..."
  - quote: "NFTs found in Alzheimer’s disease (AD) are known to result from hyperphosphorylation of tau, with the abnormal accumulation of tau resulting in NFTs."
- Rule correct? (y/n, note): 

### 9. [borderline] PMID 39514789, criterion_6: Kimi K3.1 Pro says true, majority says false (pattern 3-2)

- All verdicts: Opus 5.5: true; GPT-6.2-sol: false; DeepSeek v4.1 Flash: false; Qwen 3.8 Max: false; Kimi K3.1 Pro: true
- J = 0.435
- Dissenter (Kimi K3.1 Pro) reason: This systematic review reports and analyzes blood-derived biomarker measurements from included rodent TBI studies, including serum/plasma measurements and their severity-dependent temporal changes after injury.
  - quote: "To support this translational goal, we conducted a systematic literature review of preclinical TBI studies in rodents measuring blood levels of clinically used GFAP, UCH-L1, NfL, total-Tau (t-Tau) or phosphorylated-Tau (p-Tau) published in PubMed/EMBASE up to 10 April 2024."
  - quote: "Blood biomarkers were assessed in serum (n = 50) or plasma (n = 24)."
- Majority model (Qwen 3.8 Max) reason: The paper is a systematic review that synthesizes previously published preclinical studies measuring blood biomarkers; it does not itself measure a blood-derived analyte in this study.
  - quote: "To support this translational goal, we conducted a systematic literature review of preclinical TBI studies in rodents measuring blood levels of clinically used GFAP, UCH-L1, NfL, total-Tau (t-Tau) or phosphorylated-Tau (p-Tau) published in PubMed/EMBASE up to 10 April 2024."
  - quote: "We included all relevant preclinical rodent studies assessing at least one of the five main blood biomarkers identified (GFAP, UCH-L1, NfL, t-Tau and p-Tau)."
- Rule correct? (y/n, note): 

### 10. [borderline] PMID 38246596, criterion_5: Qwen 3.8 Max says false, majority says true (pattern 4-2)

- All verdicts: Opus 5.5: true; GPT-6.2-sol: true; Gemini 4-carbon: true; DeepSeek v4.1 Flash: true; Qwen 3.8 Max: false; Kimi K3.1 Pro: false
- J = 0.340
- Dissenter (Qwen 3.8 Max) reason: The paper is not limited to human data or patient-derived cell cultures; it explicitly discusses and proposes the use of animal models, including mouse transplantation and transgenic mouse models.
  - quote: "Finally, we propose exciting prospects for stem cell transplantation paradigms using animal models as a preclinical tool to study biomarkers in the in vivo context."
  - quote: "Stem cell transplantation paradigms, where neural, astroglial, or hematopoietic progenitor cells are injected into neonatal or adult mice and allowed to differentiate in vivo are a promising avenue to pursue (Figure 3)."
- Majority model (Opus 5.5) reason: This is a narrative review that generates no new data. Its focus is human clinical biomarker data and patient-derived iPSC cell cultures (neurons, astrocytes, microglia, organoids), not animal experiments. Animal models (mouse xenograft transplantation, CHMP2B mutant mice) appear only as cited literature or as a proposed futu...
  - quote: "Data sharing is not applicable to this article as no new data were created or analyzed in this study."
  - quote: "Somatic cells can be obtained from either healthy control individuals, or from patients with genetic or sporadic neurodegenerative disease."
- Rule correct? (y/n, note): 

## Unreliability

### 11. [unreliability] PMID 28745649, criterion_1: Gemini 4-carbon says false, majority says true (pattern 5-1)

- All verdicts: Opus 5.5: true; GPT-6.2-sol: true; Gemini 4-carbon: false; DeepSeek v4.1 Flash: true; Qwen 3.8 Max: true; Kimi K3.1 Pro: true
- J = 0.000
- Dissenter (Gemini 4-carbon) reason: This paper is a step-by-step laboratory protocol article rather than an original research article; it contains no new cohort data collection or statistical analysis, and its representative results are adapted from a previously published study.
  - quote: "The protocol described in this work was designed to determine the CR1 length polymorphism genotypes involved in susceptibility to several diseases, such as AD, systemic lupus erythematosus, and malaria."
  - quote: "This figure was adapted from Mahmoudi et al. with permission from Elsevier."
- Majority model (Opus 5.5) reason: This is a methods/protocol article presenting a new HRM-PCR genotyping technique, with a detailed experimental protocol, ethics approval, and representative results. It is not a review, perspective, poster, or preprint. It is a borderline case: there is no formal statistical analysis, and the representative data figure is ada...
  - quote: "Here, we describe an innovative method for determining the length polymorphism of the CR1 receptor."
  - quote: "The protocol for human blood collection and handling was reviewed and approved by the regional ethics committee (CPP Est II), and the protocol number is 2011-A00594-37."
- Rule correct? (y/n, note): 

### 12. [unreliability] PMID 28745649, criterion_2: Kimi K3.1 Pro says false, majority says true (pattern 4-2)

- All verdicts: Opus 5.5: true; GPT-6.2-sol: true; Gemini 4-carbon: true; DeepSeek v4.1 Flash: true; Qwen 3.8 Max: false; Kimi K3.1 Pro: false
- J = 0.171
- Dissenter (Kimi K3.1 Pro) reason: The paper is primarily a methodological protocol for CR1 length-polymorphism genotyping. AD provides the motivation and a potential application, but the method is also intended for other diseases, and no AD-specific patient, diagnostic, treatment, or biomarker evaluation is performed.
  - quote: "Here, we describe an innovative method for determining the length polymorphism of the CR1 receptor."
  - quote: "The protocol described in this work was designed to determine the CR1 length polymorphism genotypes involved in susceptibility to several diseases, such as AD, systemic lupus erythematosus, and malaria."
- Majority model (GPT-6.2-sol) reason: The paper develops a genotyping assay for CR1 length variants as genetic markers of Alzheimer’s disease susceptibility, while noting potential applications to other diseases.
  - quote: "Several studies have confirmed AD-associated single nucleotide polymorphisms (SNPs), as well as a copy-number variation (CNV) in the CR1 gene."
  - quote: "Here, we describe an innovative method for determining the length polymorphism of the CR1 receptor."
- Rule correct? (y/n, note): 

### 13. [unreliability] PMID 38546435, criterion_3: Kimi K3.1 Pro says true, majority says not_applicable (pattern 4-2)

- All verdicts: Opus 5.5: not_applicable; GPT-6.2-sol: not_applicable; Gemini 4-carbon: not_applicable; DeepSeek v4.1 Flash: not_applicable; Qwen 3.8 Max: true; Kimi K3.1 Pro: true
- J = 0.000
- Dissenter (Kimi K3.1 Pro) reason: The human-patient analyses supporting the model included 686 patients for clinical validity and 366 patients for clinical utility, both well above the n >= 50 threshold.
  - quote: "The clinical validity of this BBM test was evaluated among 686 patients with MCI or dementia and an amyloid disease prevalence rate of 55.1% from the Plasma Test for Amyloidosis Risk Screening study (a subset of the IDEAS Study, ClinicalTrials.gov Identifier: NCT02420756) and ..."
  - quote: "The final analysis included 366 patients (median age 75 years, 56% women) across 15 different US clinic sites and 43 different health care providers."
- Majority model (Opus 5.5) reason: This is a decision-tree budget impact model of a hypothetical 1-million-member health plan, and it enrolls no human participants. The patient numbers it reports (686 in validation, 366 in QUIP I) come from previously published studies used only as model inputs. If the screener instead counts the simulated cohort or those cite...
  - quote: "The model structure was a decision-tree that considered a hypothetical 1 million member US health plan 1 year after preferentially introducing the BBM testing in the clinical care pathway for the evaluation of patients aged 60 and older presenting with cognitive impairment (Fi..."
  - quote: "Based on a million member health plan, the model included 56,558 members aged 60 or older who received MMSE testing for evaluation of cognitive impairment."
- Rule correct? (y/n, note): 

### 14. [unreliability] PMID 39396997, criterion_4: GPT-6.2-sol says false, majority says true (pattern 5-1)

- All verdicts: Opus 5.5: true; GPT-6.2-sol: false; Gemini 4-carbon: true; DeepSeek v4.1 Flash: true; Qwen 3.8 Max: true; Kimi K3.1 Pro: true
- J = 0.126
- Dissenter (GPT-6.2-sol) reason: The study highlights the metabolite isobutyric acid as a candidate biomarker. Amyloid-β and inflammatory proteins are measured repeatedly, but primarily as indicators of pathology and neuroinflammation rather than as the study’s biomarker focus.
  - quote: "This study reports that IBA was prone to act on Aβ and was expected to be a marker for predicting AD lesions."
  - quote: "Additionally, SCFA and amino acids in feces exhibited an aged-dependent increase during the progression of AD, suggesting that variations in microbial metabolism could serve as predictors of AD."
- Majority model (Opus 5.5) reason: The study's main proposed biomarkers are gut-derived metabolites (SCFAs such as IBA, and amino acids). However, protein measures recur centrally throughout as key outcomes and correlates: Aβ38/40/42 by ELISA, Aβ plaques, IBA-1 and GFAP glial markers, MHC-II and inflammatory cytokines. Because amyloid-beta in particular is a c...
  - quote: "Aβ multiplex ELISA reveals significant elevations in all three Aβ species (Aβ38, Aβ40, Aβ42) in both soluble and insoluble brain lysates from Tg-M compared to WT-M (Fig. 2d)."
  - quote: "Immunostaining for allograft inflammatory factor 1 (IBA-1) and glial fibrillary acidic protein (GFAP), markers of microglial and astrocyte activation respectively, demonstrated an increased number of microglia and astrocytes in closely proximity to Aβ plaques in 5×FAD mice (Fi..."
- Rule correct? (y/n, note): 

### 15. [unreliability] PMID 31530902, criterion_5: Qwen 3.8 Max says false, majority says true (pattern 4-2)

- All verdicts: Opus 5.5: true; GPT-6.2-sol: false; Gemini 4-carbon: true; DeepSeek v4.1 Flash: true; Qwen 3.8 Max: false; Kimi K3.1 Pro: true
- J = 0.000
- Dissenter (Qwen 3.8 Max) reason: The study uses DisGeNET gene-disease associations that explicitly include animal model sources, so it is not limited to human data; no patient-derived cell cultures are described.
  - quote: "DisGeNET has a comprehensive collection of human gene-disease associations, integrating resources from expert-curated databases (UniProt, CTD, PSYGENET, ORPHANET, HPO), animal models (RGD, MGD, CTD) and text-mining results (GAD, LHGDN, BEFREE)."
- Majority model (Opus 5.5) reason: The study is purely computational: SEA-based target prediction from herbal compound structures, linked to diseases via the DisGeNET database. No animal experiments or cell cultures (patient-derived or otherwise) are performed. DisGeNET integrates some animal-model-derived gene-disease association data (RGD, MGD), but this is ...
  - quote: "On the SEA Search Server (http://sea.bkslab.org), we used ChEMBL (EBI medicinal chemistry database) version 16 as the reference library and ECFP4 as the fingerprint."
  - quote: "Follow-up in vitro and in vivo tests can further confirm and improve these predictions."
- Rule correct? (y/n, note): 

### 16. [unreliability] PMID 38145469, criterion_6: Gemini 4-carbon says false, majority says true (pattern 5-1)

- All verdicts: Opus 5.5: true; GPT-6.2-sol: true; Gemini 4-carbon: false; DeepSeek v4.1 Flash: true; Qwen 3.8 Max: true; Kimi K3.1 Pro: true
- J = 0.221; dissenter's repeated draws (RQ2 L1): unanimous
- Dissenter (Gemini 4-carbon) reason: No candidate blood-based biomarker is measured and analyzed in relation to disease status, risk, or progression. Disease biomarkers in this trial were assessed using amyloid PET, CSF, and MRI, while blood assays were limited to APOE genotyping and vaccine immunogenicity/safety monitoring (serum Aβ-specific IgG titers and T-ce...
  - quote: "Individuals with and without evidence of Aβ plaques, as measured by PET or cerebrospinal fluid (CSF), were recruited, with the objective to characterize treatment biomarkers as well as cognitive effects."
  - quote: "Aβ‐specific IgG titers were measured in the active treatment group only (Figure 2), with 41/42 (97.6%) participants exposed to CAD106 having measurable Aβ‐specific IgG titers in serum at ≥1 time point."
- Majority model (DeepSeek v4.1 Flash) reason: The study measured Aβ-specific immunoglobulin G titers in serum (a blood compartment) in CAD106-treated participants and analyzed them as a pharmacodynamic/response marker, including correlating antibody titers with annualized change in amyloid PET Centiloid. Thus a blood-derived analyte was measured and analyzed in relation ...
  - quote: "Aβ‐antibody response was measured at scheduled visits by determination of Aβ‐specific immunoglobulin G (IgG) titers in serum using enzyme‐linked immunosorbent assay (ELISA) methods."
  - quote: "Aβ‐specific IgG titers were measured in the active treatment group only (Figure 2), with 41/42 (97.6%) participants exposed to CAD106 having measurable Aβ‐specific IgG titers in serum at ≥1 time point."
- Rule correct? (y/n, note): 

### 17. [unreliability] PMID 40418517, criterion_1: Opus 5.5 says false, majority says true (pattern 5-1)

- All verdicts: Opus 5.5: false; GPT-6.2-sol: true; Gemini 4-carbon: true; DeepSeek v4.1 Flash: true; Qwen 3.8 Max: true; Kimi K3.1 Pro: true
- J = 0.000
- Dissenter (Opus 5.5) reason: This is primarily a conceptual bioethical analysis or perspective that re-examines existing ethical debates. It uses an illustrative qualitative walkthrough of four apps (two only via websites and secondary sources) and has no systematic data collection or statistical analysis.
  - quote: "This paper reexamines bioethical discussions surrounding dementia prevention in the context of mHealth apps."
  - quote: "This paper critically examines dementia prevention strategies through the lenses of mHealth technologies."
- Majority model (GPT-6.2-sol) reason: The authors collected original data through app walkthroughs and systematically analyzed four case studies. This is original qualitative research, even though it does not use statistical analysis.
  - quote: "We selected four apps from the market, each representing a different type of app, and conducted a systematic analysis using the qualitative walkthrough method for the study of apps (Light et al.; Meister and Slunecko; Duguay and Gold-Apel)."
  - quote: "The steps of the walkthrough follow the chronology of a typical app experience, including onboarding, everyday use, and offboarding, with the researcher taking field notes in a research journal."
- Rule correct? (y/n, note): 

### 18. [unreliability] PMID 40868991, criterion_2: Opus 5.5 says true, majority says false (pattern 5-1)

- All verdicts: Opus 5.5: true; GPT-6.2-sol: false; Gemini 4-carbon: false; DeepSeek v4.1 Flash: false; Qwen 3.8 Max: false; Kimi K3.1 Pro: false
- J = 0.173
- Dissenter (Opus 5.5) reason: This is a borderline call. The review's primary disease is DLB, not AD. However, concomitant AD pathology and AD-specific biomarkers (amyloid-β, tau) are a central and extensively covered theme, with dedicated sections on AD co-pathology and on CSF, plasma and PET amyloid/tau biomarkers. Given the criterion's explicit inclusi...
  - quote: "Alzheimer disease (AD) co-pathology (intermediate or high ADNC), defined by a higher burden of tau neurofibrillary tangles (NFTs) and Aβ or neuritic plaques, is present in 28–89% of DLB individuals"
  - quote: "Concomitant AD pathology in DLB can be predicted in vivo by means of CSF, plasma, MRI, and PET biomarkers"
- Majority model (Kimi K3.1 Pro) reason: The review primarily concerns dementia with Lewy bodies and its co-pathologies. AD pathology and amyloid/tau biomarkers are discussed specifically as concomitant features of DLB, rather than AD being the main disease focus.
  - quote: "This review discusses the kind and frequency of the different co-pathologies in DLB and their clinical impact."
  - quote: "Concomitant AD pathology in DLB can be predicted in vivo by means of CSF, plasma, MRI, and PET biomarkers, whereas the most prominent technique to date for identifying LP is the αSyn seeding amplification assay (SAA)."
- Rule correct? (y/n, note): 

### 19. [unreliability] PMID 28856569, criterion_4: Kimi K3.1 Pro says true, majority says false (pattern 5-1)

- All verdicts: Opus 5.5: false; GPT-6.2-sol: false; Gemini 4-carbon: false; DeepSeek v4.1 Flash: false; Qwen 3.8 Max: false; Kimi K3.1 Pro: true
- J = 0.207
- Dissenter (Kimi K3.1 Pro) reason: Protein pathology is central and recurrent: amyloid-beta and tau frame the disease rationale, amyloid-beta oligomerization is a proposed drug target, and amyloid production informs interpretation of the CSF results, although the study measures drug pharmacokinetics rather than protein biomarker levels.
  - quote: "The pathogenesis of AD is believed to include two primary neuropathologies: (a) extracellular protein plaques principally composed of amyloid-beta (Aβ) peptides, also known as amyloid plaques; and (b) intracellular tangles of fibrils composed of tau protein found inside of neu..."
  - quote: "Cromolyn, which has been approved for use since the 1970s for the treatment of asthma and allergic rhinitis, has been shown to bind to and to inhibit Aβ peptide oligomerization at nanomolar concentrations in vivo."
- Majority model (GPT-6.2-sol) reason: Amyloid-beta recurs as a therapeutic rationale, but the study measures cromolyn and ibuprofen concentrations, not amyloid-beta, tau, or other protein biomarkers.
  - quote: "Thus, the primary objective of this study was to investigate the pharmacokinetics of combined cromolyn and ibuprofen administration, in plasma and cerebrospinal fluid (CSF), in healthy elderly volunteers."
  - quote: "The levels of cromolyn and ibuprofen observed in the CSF are estimated to be sufficient to titrate the estimated daily 17.7 ng of amyloid production and the associated inflammatory response."
- Rule correct? (y/n, note): 

### 20. [unreliability] PMID 36677925, criterion_5: Gemini 4-carbon says true, majority says false (pattern 5-1)

- All verdicts: Opus 5.5: false; GPT-6.2-sol: false; Gemini 4-carbon: true; DeepSeek v4.1 Flash: false; Qwen 3.8 Max: false; Kimi K3.1 Pro: false
- J = 0.281
- Dissenter (Gemini 4-carbon) reason: The study uses only postmortem human brain tissue samples (AD, PD, and cognitively normal controls) for all reported in vitro experiments, with no animal tissue sources, animal ethics approvals, or animal experimental results; evaluation in 5xFAD transgenic mice is explicitly described as future work (noting a stray mention i...
  - quote: "Human postmortem brain tissue samples were obtained from Banner Sun Health Research Institute (BHRI), Sun City, AZ, and UCI MIND brain tissue repository for in vitro experiments."
  - quote: "It exhibited high binding to Aβ plaques in postmortem human AD brain tissues in vitro."
- Majority model (Opus 5.5) reason: Most experiments use postmortem human brain tissue (no cell cultures), but the Methods state that the Aβ binding-affinity competition assays were also run in 5xFAD transgenic mouse tissue. That is animal model use.
  - quote: "For measurement of affinity to Aβ plaques, competition of IAZA was carried out with [125I]IBETA (1 nM) in various regions in human AD brain sections and 5xFAD mice."
  - quote: "Human postmortem brain tissue samples were obtained from Banner Sun Health Research Institute (BHRI), Sun City, AZ, and UCI MIND brain tissue repository for in vitro experiments."
- Rule correct? (y/n, note): 
