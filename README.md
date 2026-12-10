# ipv-neuroimaging-representation-mcfarland

Hello, Researcher! 

This repository includes scripts to reproduce the analyses reported in:

McFarland, C. W., Kucyi, A., & Valera, E. M. (2026). Neuroimaging research on intimate partner violence can underrepresent the most affected survivors. bioRxiv. https://doi.org/10.64898/2026.09.23.753381

It contains the complete pipeline for analyzing screening, interview, questionnaire, and resting-state fMRI head-motion data from a community cohort of women with lifetime exposure to physical intimate partner violence (IPV), collected as part of a study of IPV-related brain injury in the Valera Lab at Massachusetts General Hospital and Harvard Medical School (PI: Eve M. Valera). The workflow spans questionnaire scoring and the analysis of three stages of neuroimaging sample construction: eligibility, participation, and head-motion quality control.

Workflow Overview:

1. Scoring and Injury Exposure

These scripts score the questionnaires and summarize the brain injury exposure used across all analyses.

01_score_ctq_casr.py
Scores the Childhood Trauma Questionnaire–Short Form (25-item total; minimization–denial items scored separately) and the Composite Abuse Scale (Revised)–Short Form (past-12-month frequency, range 0–75) from item-level REDCap data.

02_injury_distribution.py
Summarizes the distribution of cumulative partner-inflicted brain injury count and applies winsorizing at 25.

2. Sample Construction Analyses (Python 3.12)

These scripts reproduce all results and supplementary tables in the manuscript.

03_stage1_eligibility.py

Stage: Eligibility
Analyses: Neuroimaging eligibility among behaviorally eligible women, reasons for ineligibility, criteria retained throughout versus initial but dropped (Supplementary Table 2); eligibility by recruitment source; eligibility by year of screening (Supplementary Table 8).

04_stage2_participation.py

Stage: Participation
Analyses: Comparison of enrolled women with and without resting-state fMRI data across socioeconomic, psychiatric, neurobehavioral, injury, abuse, and demographic measures (Supplementary Table 1), with Neurobehavioral Symptom Inventory subdomains following the four-factor structure validated in women with IPV-related brain injury (Karr et al.); brain injuries from causes other than a partner; participation by year of screening; recruitment source across all stages (Supplementary Table 7).

05_stage3_motion_qc.py

Stage: Quality control
Analyses: Head-motion exclusion by partner-inflicted brain injury count at mean framewise displacement thresholds of 0.15, 0.20, and 0.30 mm; injury threshold and leave-one-out sensitivity analyses (Supplementary Tables 3–5); head motion by scanner software period, scan date, and symptom scores; exclusion when brain injuries from all causes are counted; Neurobehavioral Symptom Inventory sensory and vestibular items by cumulative brain injury.

Supplementary Table 6 (types of magnetic-resonance contraindication) was coded by hand from free-text screening notes and is not reproduced by these scripts.

Data files (data/, not included in this repository) and notes on scoring:
- screening_eligibility.csv also holds recruitment_source (coded from "how did you hear about the study") and screen_year.
- cohort_measures.csv also holds recruitment_source and screen_year from each woman's linked screening record, imaging_eligible_at_screening, and nonpartner_bi_count (adult and childhood brain injuries from causes other than a partner).
- fmri_motion.csv also holds scanner_software (syngo MR E11 or XA30) and scan_date.
- screening_reclassification.csv: three women with no failing screening item recorded were excluded for substance use (reclassified_as = "sud").
- CTQ item 28 is stored in REDCap under the misspelled field name "ctw28"; 01_score_ctq_casr.py accepts that name so the 25-item total is complete.
- The combined symptom score is the mean of the z-scored PHQ-9, GAD-7, and PCL-5.
