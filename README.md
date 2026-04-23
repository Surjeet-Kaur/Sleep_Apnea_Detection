Sleep Apnea Detection using Deep Learning

Overview

This project focuses on detecting sleep apnea events from physiological signals using deep learning models. The system processes respiration-related signals (Flow and Rib) and classifies 30-second windows into:

0 → Normal breathing
1 → Apnea event

The models are evaluated using Leave-One-Participant-Out Cross-Validation (LOPO-CV) to ensure subject-independent performance.

Dataset
Can be downloaded from https://physionet.org/content/ucddb/1.0.0/
Only first 5 subjects are used for building the models.
