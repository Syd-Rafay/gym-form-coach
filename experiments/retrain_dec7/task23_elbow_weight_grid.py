#!/usr/bin/env python3
"""TASK 23: Fresh-clip elbow probability diagnostic + 5-session LOSO elbow-weight grid.

Reads combined_sessions_dec7.csv, models/curl_form_classifier.joblib, and candidate_d15.joblib (read-only).
Writes ONLY experiments/retrain_dec7/combined_5sessions.csv and task23_report.json (NO models saved).
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, recall_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
COMBINED_4_CSV = OUT_DIR / "combined_sessions_dec7.csv"
COMBINED_5_CSV = OUT_DIR / "combined_5sessions.csv"

CLASS_ORDER = ["good", "elbow", "hip_swing", "spine_shoulder"]
SESSIONS_5 = ["original", "suffix_1", "IMG_0740", "IMG_0733", "fresh_1"]
ELBOW_FACTORS = [1.0, 0.75, 0.5, 0.25]

FRESH_CSV_TEXT = """rep_number,arm,predicted_class,display_class,unsure,top_probability,prob_good,prob_elbow,prob_hip_swing,prob_spine_shoulder,discard_reason,start_time_sec,end_time_sec,top_reason_1,top_reason_2,top_reason_3,arm,min_elbow_angle,max_elbow_angle,rom_elbow_angle,mean_elbow_angle,std_elbow_angle,max_upper_arm_dev,mean_upper_arm_dev,std_upper_arm_dev,max_wrist_lateral_dev,mean_wrist_lateral_dev,max_torso_dev,mean_torso_dev,std_torso_dev,max_shoulder_tilt,mean_shoulder_tilt,min_contra_elbow_angle,max_contra_elbow_angle,mean_contra_elbow_angle,max_contra_upper_arm_dev,duration_sec,rep_frames_count
1,left,elbow,Elbow Flare,false,0.999809,0.000090,0.999809,0.000055,0.000045,,0.763,2.081,torso lean variability (deg) (+2.136),shoulder tilt (deg) (+1.829),rep duration (s) (+1.376),left,55.4231,145.6668,90.2437,81.4763,26.2620,25.1222,22.0441,1.4440,0.0849,0.0282,14.0156,12.1582,1.2795,0.6385,0.2367,65.0298,135.1810,84.3472,28.8872,1.318,80
1,right,elbow,Elbow Flare,false,0.999109,0.000096,0.999109,0.000656,0.000138,,0.496,2.098,wrist lateral deviation (m) (+1.464),upper-arm lateral deviation (deg) (+1.413),mean torso lean (deg) (+1.390),right,65.0298,164.1674,99.1376,95.8956,32.0587,28.8872,22.8687,2.0331,0.0834,0.0401,14.0156,12.4025,1.2777,0.6385,0.2379,55.4231,178.0471,95.6219,25.2790,1.602,97
2,left,elbow,Elbow Flare,false,0.999438,0.000520,0.999438,0.000034,0.000008,,3.181,4.750,torso lean variability (deg) (+2.099),shoulder tilt (deg) (+1.396),mean torso lean (deg) (+1.291),left,59.3921,140.0718,80.6797,77.3654,23.6306,29.6663,23.1032,3.1976,0.0783,0.0239,14.1856,12.1911,1.2732,0.8411,0.3646,62.9283,137.1708,82.9767,31.2119,1.569,95
2,right,elbow,Elbow Flare,false,0.999096,0.000407,0.999096,0.000484,0.000013,,2.781,4.750,elbow angle variability (deg) (-1.845),upper-arm lateral deviation (deg) (+1.803),contralateral upper-arm deviation (deg) (+1.652),right,62.9283,165.5061,102.5778,98.8216,34.8019,31.2119,22.8753,3.7792,0.0809,0.0314,14.1856,12.5228,1.3154,0.8411,0.3262,59.3921,173.7554,94.5920,29.6663,1.969,119
3,left,elbow,Elbow Flare,false,0.996780,0.002438,0.996780,0.000749,0.000032,,5.933,7.685,torso lean variability (deg) (+3.053),mean torso lean (deg) (+1.655),contralateral upper-arm deviation (deg) (+0.793),left,49.1503,136.8736,87.7233,77.2395,27.0133,26.0528,21.0186,1.9739,0.0567,0.0202,14.0869,11.7662,1.5301,1.2677,0.5782,65.1626,133.5098,89.6591,27.2762,1.752,106
3,right,elbow,Elbow Flare,false,0.980343,0.003290,0.980343,0.016321,0.000046,,5.666,7.718,mean torso lean (deg) (+1.749),upper-arm lateral deviation (deg) (+1.146),elbow angle variability (deg) (-1.137),right,65.1626,161.1742,96.0116,103.0190,30.8576,27.3009,19.8921,3.6140,0.0605,0.0240,14.0869,12.0680,1.5945,1.2677,0.5212,49.1503,173.0104,89.2021,26.0528,2.052,124
4,left,elbow,Elbow Flare,false,0.997949,0.001948,0.997949,0.000077,0.000026,,9.286,11.336,torso lean variability (deg) (+4.117),mean torso lean (deg) (+1.724),mean upper-arm deviation (deg) (+1.054),left,59.6746,139.3314,79.6568,80.4880,24.4141,28.6151,25.1595,2.6660,0.0577,0.0312,14.3902,11.6947,1.8174,1.2439,0.6106,64.5502,138.7479,85.3360,27.8773,2.050,124
4,right,elbow,Elbow Flare,false,0.994781,0.003980,0.994781,0.001194,0.000045,,8.936,11.353,torso lean variability (deg) (+4.190),rep frame count (-1.623),elbow angle variability (deg) (+1.615),right,64.5502,163.4733,98.9231,98.1537,32.8249,27.8773,20.9227,3.4544,0.0806,0.0244,14.3902,12.0100,1.8368,1.2439,0.5650,59.6746,174.7937,93.1400,28.6151,2.417,146
5,left,elbow,Elbow Flare,false,0.975907,0.023827,0.975907,0.000219,0.000047,,12.771,14.956,torso lean variability (deg) (+2.943),shoulder tilt (deg) (+1.829),mean torso lean (deg) (+1.455),left,61.0425,140.4122,79.3697,80.4358,24.8940,28.3692,23.2030,1.8974,0.0417,0.0092,14.5054,12.0039,1.5026,0.6391,0.3721,64.1339,138.5037,88.7262,27.5026,2.185,132
5,right,elbow,Elbow Flare,false,0.955419,0.043972,0.955419,0.000350,0.000259,,12.005,14.956,rep frame count (-3.077),rep duration (s) (-3.055),torso lean variability (deg) (+2.943),right,64.1339,164.4012,100.2673,114.0968,38.4150,27.5026,19.6310,4.6893,0.0807,0.0318,14.5054,12.4496,1.5015,0.6391,0.3531,61.0425,173.2047,103.2173,28.3692,2.951,178
6,left,elbow,Elbow Flare,false,1.000000,0.000000,1.000000,0.000000,0.000000,,15.773,17.858,elbow angle variability (deg) (+4.409),contralateral upper-arm deviation (deg) (+4.025),mean upper-arm deviation (deg) (+3.371),left,38.8793,168.2045,129.3252,100.5812,47.1492,51.8719,46.7420,5.0096,0.1509,0.0741,13.7580,12.2380,1.1101,1.8903,0.7385,58.7912,163.4068,105.8422,56.2868,2.085,126
6,right,elbow,Elbow Flare,false,1.000000,0.000000,1.000000,0.000000,0.000000,,15.790,17.891,mean upper-arm deviation (deg) (+3.550),contralateral upper-arm deviation (deg) (+3.532),mean wrist lateral deviation (m) (+2.666),right,58.7912,162.4950,103.7038,105.8867,36.6510,56.2868,48.3991,6.4458,0.1722,0.0909,13.7580,12.2363,1.1024,1.8903,0.7330,38.8793,166.8350,100.7553,51.8719,2.101,127
7,left,elbow,Elbow Flare,false,1.000000,0.000000,1.000000,0.000000,0.000000,,19.141,20.743,contralateral upper-arm deviation (deg) (+4.276),mean upper-arm deviation (deg) (+3.844),upper-arm lateral deviation (deg) (+2.604),left,32.3518,142.1674,109.8156,71.3598,28.0075,56.1244,51.1382,4.9108,0.1468,0.0448,13.7613,11.9376,1.0911,1.9045,0.9256,60.6656,132.6137,84.1407,58.5497,1.602,97
7,right,elbow,Elbow Flare,false,1.000000,0.000000,1.000000,0.000000,0.000000,,18.758,20.776,contralateral upper-arm deviation (deg) (+4.006),wrist lateral deviation (m) (+3.997),mean upper-arm deviation (deg) (+3.667),right,60.6656,154.1252,93.4596,96.8608,29.7466,58.5497,49.4892,7.2886,0.2381,0.0869,13.7613,12.0948,1.0245,1.9045,0.7601,32.3518,177.7479,90.1185,56.1244,2.018,122
8,left,elbow,Elbow Flare,false,1.000000,0.000000,1.000000,0.000000,0.000000,,21.826,23.311,contralateral upper-arm deviation (deg) (+4.046),mean upper-arm deviation (deg) (+3.764),upper-arm lateral deviation (deg) (+2.625),left,26.1025,140.6366,114.5341,60.9159,32.1096,56.4102,50.3980,4.9523,0.1501,0.0474,13.7125,11.5275,1.3634,1.5026,0.8948,57.4751,131.1047,78.4111,56.4807,1.485,90
8,right,elbow,Elbow Flare,false,1.000000,0.000000,1.000000,0.000000,0.000000,,21.560,23.345,wrist lateral deviation (m) (+4.431),contralateral upper-arm deviation (deg) (+4.038),mean upper-arm deviation (deg) (+3.807),right,57.4751,153.1466,95.6715,89.0398,30.4653,56.4807,50.7961,4.8354,0.2599,0.0848,13.7125,11.7656,1.3555,1.5026,0.7977,26.1025,176.4196,77.6423,56.4102,1.785,108
9,left,elbow,Elbow Flare,false,1.000000,0.000000,1.000000,0.000000,0.000000,,24.328,26.046,contralateral upper-arm deviation (deg) (+4.979),elbow angle variability (deg) (+4.859),mean upper-arm deviation (deg) (+4.470),left,20.2263,176.5016,156.2753,75.1803,49.4645,66.1373,56.9669,7.2042,0.2407,0.0774,13.5235,11.6501,1.2531,1.6315,0.7047,62.4421,148.0373,89.8933,64.8550,1.718,104
9,right,elbow,Elbow Flare,false,1.000000,0.000000,1.000000,0.000000,0.000000,,24.245,26.080,contralateral upper-arm deviation (deg) (+5.122),mean upper-arm deviation (deg) (+4.293),wrist lateral deviation (m) (+3.997),right,62.4421,154.2052,91.7631,93.5182,30.3534,64.8550,55.3231,7.5368,0.2406,0.0942,13.5235,11.7119,1.2385,1.6315,0.6733,20.2263,177.8456,81.0434,66.1373,1.835,111
10,left,elbow,Elbow Flare,false,1.000000,0.000000,1.000000,0.000000,0.000000,,27.463,29.065,contralateral upper-arm deviation (deg) (+4.781),mean upper-arm deviation (deg) (+4.333),upper-arm lateral deviation (deg) (+3.295),left,33.0723,142.6246,109.5523,65.6856,31.5561,65.5684,55.6955,8.0855,0.1846,0.0645,13.5777,11.3657,1.2958,1.2392,0.6363,52.2197,125.2944,78.3671,63.0758,1.602,97
10,right,elbow,Elbow Flare,false,1.000000,0.000000,1.000000,0.000000,0.000000,,27.096,29.165,contralateral upper-arm deviation (deg) (+5.058),mean upper-arm deviation (deg) (+4.011),wrist lateral deviation (m) (+3.780),right,52.2197,153.9351,101.7154,92.7642,31.5773,63.0758,52.6952,7.7716,0.2305,0.1096,13.5777,11.6318,1.2589,1.2392,0.6603,33.0723,176.9477,87.6759,65.5684,2.069,125
11,left,spine_shoulder,Spine / Shoulder Tilt,false,0.998164,0.000000,0.000552,0.001284,0.998164,,31.300,32.716,wrist lateral deviation (m) (+8.825),elbow angle variability (deg) (-6.418),mean wrist lateral deviation (m) (+4.216),left,43.2876,175.5440,132.2564,90.8095,47.3003,10.6854,2.5945,2.8958,0.1666,0.0992,19.1137,13.1954,2.5014,2.0529,0.9870,56.2334,169.0481,105.1604,15.6111,1.416,86
11,right,spine_shoulder,Spine / Shoulder Tilt,false,0.999578,0.000000,0.000026,0.000396,0.999578,,30.800,32.733,wrist lateral deviation (m) (+8.053),elbow angle variability (deg) (-6.187),torso lean (deg) (+3.938),right,56.2334,171.8212,115.5878,125.4731,46.4764,15.6111,7.6294,3.4838,0.1566,0.0936,19.1137,13.4702,2.2401,2.0529,0.9474,43.2876,175.5962,112.9303,11.0828,1.933,117
12,right,spine_shoulder,Spine / Shoulder Tilt,false,0.894506,0.000000,0.000162,0.105332,0.894506,,33.051,35.268,elbow angle variability (deg) (-5.950),wrist lateral deviation (m) (+3.426),torso lean (deg) (+3.334),right,60.8093,172.2761,111.4668,120.3624,45.6396,9.4655,5.7956,2.2257,0.1013,0.0561,18.4358,13.2586,2.3126,1.9146,0.7664,34.2776,179.1430,117.5431,15.7366,2.217,134
12,left,spine_shoulder,Spine / Shoulder Tilt,false,0.632293,0.000000,0.058514,0.309193,0.632293,,34.051,35.285,wrist lateral deviation (m) (+4.197),torso lean (deg) (+3.334),mean elbow angle (deg) (-2.155),left,34.2776,142.8831,108.6055,71.2172,29.9147,15.7366,4.8540,3.9127,0.1079,0.0555,18.4358,12.0172,2.3462,1.9146,1.0042,60.8093,149.0601,82.5200,9.4655,1.234,75
13,left,hip_swing,Hip Swing / Momentum,false,0.884421,0.000011,0.107271,0.884421,0.008297,,36.953,38.220,contralateral upper-arm deviation (deg) (+2.201),mean torso lean (deg) (-1.977),mean upper-arm deviation (deg) (+1.603),left,34.4106,138.8162,104.4056,66.9800,28.4995,11.4485,6.4157,3.4215,0.0797,0.0436,15.4814,11.8609,2.0295,1.5061,0.8630,59.6971,132.6983,76.9768,7.4769,1.267,77
13,right,hip_swing,Hip Swing / Momentum,false,0.965776,0.000002,0.014700,0.965776,0.019522,,36.936,38.253,contralateral minimum elbow angle (deg) (+2.899),contralateral mean elbow angle (deg) (+2.473),mean wrist lateral deviation (m) (-1.917),right,59.6971,140.6383,80.9412,79.2551,21.4198,7.4769,3.4610,2.5166,0.0814,0.0562,15.7973,11.9402,2.0464,1.5061,0.8753,34.4106,145.0243,69.8396,11.4485,1.317,80
14,left,spine_shoulder,Spine / Shoulder Tilt,false,0.992296,0.000000,0.002312,0.005392,0.992296,,39.971,41.340,torso lean (deg) (+5.238),wrist lateral deviation (m) (+4.197),mean elbow angle (deg) (-2.196),left,43.6272,139.4528,95.8256,70.7751,23.3469,15.4460,8.0267,3.9574,0.1096,0.0354,20.5479,10.8183,3.0259,2.0962,0.7352,63.5720,133.2985,90.1199,8.1416,1.369,83
14,right,spine_shoulder,Spine / Shoulder Tilt,false,0.722604,0.000000,0.000800,0.276596,0.722604,,39.938,41.356,torso lean (deg) (+5.238),wrist lateral deviation (m) (+2.654),contralateral minimum elbow angle (deg) (-2.201),right,63.5720,141.1144,77.5424,95.3843,27.2994,8.1416,3.7924,2.7473,0.0857,0.0471,20.5479,10.9802,3.0906,2.0962,0.7365,43.6272,151.8326,73.4881,15.4460,1.418,86
15,left,spine_shoulder,Spine / Shoulder Tilt,false,0.949153,0.000000,0.009951,0.040895,0.949153,,43.040,44.391,torso lean (deg) (+6.177),mean elbow angle (deg) (-2.882),wrist lateral deviation (m) (+2.654),left,27.3100,139.7234,112.4134,63.2966,23.8020,14.2929,8.8141,3.7648,0.0850,0.0445,21.5860,10.9249,3.0342,1.6085,1.0066,67.4237,134.9162,83.5616,9.3662,1.351,82
15,right,spine_shoulder,Spine / Shoulder Tilt,false,0.605421,0.000000,0.000651,0.393928,0.605421,,43.006,44.425,torso lean (deg) (+6.177),contralateral minimum elbow angle (deg) (-3.437),contralateral mean elbow angle (deg) (-2.722),right,67.4237,143.3992,75.9755,93.8032,26.1625,9.3662,5.4434,3.0456,0.0921,0.0505,21.5860,11.0844,3.0687,1.6085,1.0094,27.3100,149.0369,67.1462,14.2929,1.419,86
16,right,elbow,Elbow Flare,false,0.999243,0.000052,0.999243,0.000624,0.000081,,48.410,50.628,contralateral upper-arm deviation (deg) (+4.064),elbow angle variability (deg) (-3.109),upper-arm lateral deviation (deg) (+2.418),right,46.1354,167.3349,121.1995,130.8550,41.8342,34.8719,15.7815,8.3054,0.0927,0.0624,14.8454,12.7309,1.5051,1.3027,0.7037,44.2540,178.8921,142.0274,43.5631,2.218,134
16,left,elbow,Elbow Flare,false,0.999992,0.000000,0.999992,0.000008,0.000000,,52.013,53.113,mean torso lean (deg) (+3.986),upper-arm lateral deviation (deg) (+3.798),mean upper-arm deviation (deg) (+3.228),left,46.3002,145.4121,99.1119,73.8895,29.1900,43.0949,33.3207,7.3749,0.0908,0.0333,13.5710,10.0076,2.1187,2.0760,1.0610,57.7473,138.3745,79.7318,29.6171,1.100,67
17,right,elbow,Elbow Flare,false,0.942788,0.000000,0.942788,0.057146,0.000065,,51.061,53.113,contralateral upper-arm deviation (deg) (+3.982),elbow angle variability (deg) (-3.190),upper-arm lateral deviation (deg) (+1.536),right,57.7473,160.5762,102.8289,115.3245,42.2808,29.6171,17.8384,7.9320,0.0762,0.0444,15.9485,12.2875,2.9753,2.0760,0.7876,46.3002,178.7065,120.2761,43.0949,2.052,124
18,right,elbow,Elbow Flare,false,0.998759,0.000000,0.998759,0.001241,0.000000,,54.146,55.681,contralateral upper-arm deviation (deg) (+5.541),mean torso lean (deg) (+3.356),elbow angle variability (deg) (-3.267),right,40.7202,161.8473,121.1271,88.7541,42.7083,31.9497,23.1616,7.0337,0.0815,0.0352,16.2479,10.5877,2.5881,2.0929,0.9402,30.8451,177.4985,88.0808,52.0724,1.535,93
17,left,elbow,Elbow Flare,false,1.000000,0.000000,1.000000,0.000000,0.000000,,54.498,55.698,upper-arm lateral deviation (deg) (+5.307),mean upper-arm deviation (deg) (+4.617),mean torso lean (deg) (+4.475),left,30.8451,140.9832,110.1381,65.5055,29.1609,52.0724,41.0533,8.8486,0.0963,0.0320,13.0640,9.5553,1.8220,2.0929,0.9948,40.7202,147.6850,70.5465,31.9497,1.200,73
19,right,elbow,Elbow Flare,false,0.999957,0.000001,0.999957,0.000042,0.000000,,57.083,58.616,contralateral upper-arm deviation (deg) (+5.123),mean torso lean (deg) (+4.084),upper-arm lateral deviation (deg) (+2.633),right,41.5565,142.9311,101.3746,70.9691,26.7489,36.1472,23.5603,6.1615,0.0805,0.0270,12.9305,9.9200,1.6002,2.7108,1.2651,33.0808,139.4352,65.9961,49.6645,1.533,93
18,left,elbow,Elbow Flare,false,0.999999,0.000000,0.999999,0.000001,0.000000,,57.066,58.633,upper-arm lateral deviation (deg) (+4.902),mean upper-arm deviation (deg) (+4.376),mean torso lean (deg) (+4.019),left,33.0808,141.4396,108.3588,67.5832,31.4317,49.6645,39.7137,7.8864,0.0796,0.0205,12.9305,9.9807,1.6365,2.7108,1.2510,41.5565,147.8146,72.4737,36.1472,1.567,95
19,left,elbow,Elbow Flare,false,0.999992,0.000008,0.999992,0.000000,0.000000,,60.135,61.935,torso lean variability (deg) (+3.530),mean torso lean (deg) (+3.448),shoulder tilt (deg) (-2.826),left,44.2328,140.1324,95.8996,68.3631,25.4993,46.7796,35.7884,7.2773,0.1271,0.0255,12.8772,9.7048,1.6619,2.7948,1.4494,51.6336,139.6582,73.8744,30.8432,1.800,109
20,right,elbow,Elbow Flare,false,0.997039,0.000000,0.997039,0.002960,0.000001,,59.685,61.935,contralateral upper-arm deviation (deg) (+4.623),wrist lateral deviation (m) (+3.262),mean torso lean (deg) (+3.150),right,51.6336,164.7399,113.1063,89.8362,37.7751,30.8432,22.3527,7.2350,0.1069,0.0348,18.8956,10.7841,2.7579,2.7948,1.2810,44.2328,178.8343,88.6007,46.7796,2.250,136"""

PROTECTED = [
    REPO_ROOT / "models/curl_form_classifier.joblib",
    REPO_ROOT / "models/curl_form_classifier_meta.json",
    REPO_ROOT / "models/curl_good_reference.json",
    REPO_ROOT / "models/curl_score_model.joblib",
    OUT_DIR / "candidate_d15.joblib",
    OUT_DIR / "combined_sessions_dec7.csv",
]

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(65536), b""):
            h.update(b)
    return h.hexdigest()

hashes_before = {str(p.relative_to(REPO_ROOT)): sha256(p) for p in PROTECTED}

orig_model = joblib.load(REPO_ROOT / "models/curl_form_classifier.joblib")
orig_meta = json.loads((REPO_ROOT / "models/curl_form_classifier_meta.json").read_text())
cand_model = joblib.load(OUT_DIR / "candidate_d15.joblib")
cand_meta = json.loads((OUT_DIR / "candidate_d15_meta.json").read_text())

fresh = pd.read_csv(io.StringIO(FRESH_CSV_TEXT))
assert (fresh["arm"] == fresh["arm.1"]).all()
fresh = fresh.drop(columns=["arm.1"])
fresh["arm_str"] = fresh["arm"].astype(str)
fresh["arm"] = (fresh["arm_str"] == "right").astype(int)

def map_label(n):
    if 1 <= n <= 5: return "good"
    if 6 <= n <= 10: return "elbow"
    if 11 <= n <= 15: return "spine_shoulder"
    if 16 <= n <= 20: return "hip_swing"
    raise ValueError(n)

fresh["label"] = fresh["rep_number"].map(map_label)
fresh["session_id"] = "fresh_1"
fresh["source_type"] = "phone_export"
fresh["source_file"] = "fresh_1_pasted_csv"

# 1. Diagnostic on 39-row fresh clip
def elbow_diag(model, feats, X_df):
    classes = list(model.classes_)
    e_idx = classes.index("elbow")
    probs = model.predict_proba(X_df)
    preds = model.predict(X_df)
    rows = []
    for i in range(len(X_df)):
        if preds[i] == "elbow":
            t_cls = fresh.loc[i, "label"]
            t_idx = classes.index(t_cls)
            p_e = float(probs[i, e_idx])
            p_t = float(probs[i, t_idx])
            rows.append({
                "rep_number": int(fresh.loc[i, "rep_number"]),
                "arm": fresh.loc[i, "arm_str"],
                "true_class": t_cls,
                "prob_elbow": p_e,
                "prob_true": p_t,
                "margin_elbow_minus_true": p_e - p_t,
            })
    n_conf = sum(1 for r in rows if r["prob_elbow"] > 0.80)
    n_marg = sum(1 for r in rows if r["prob_elbow"] < 0.60)
    n_mid = len(rows) - n_conf - n_marg
    return {
        "n_predicted_elbow": len(rows),
        "n_confident_gt_0.80": n_conf,
        "n_marginal_lt_0.60": n_marg,
        "n_between_0.60_0.80": n_mid,
        "rows": rows,
    }

diag_orig = elbow_diag(orig_model, orig_meta["feature_names"], fresh[orig_meta["feature_names"]])
diag_cand = elbow_diag(cand_model, cand_meta["feature_names"], fresh[cand_meta["feature_names"]])

# 2. Build combined_5sessions.csv
comb4 = pd.read_csv(COMBINED_4_CSV)
comb5 = pd.concat([comb4, fresh[comb4.columns]], ignore_index=True)
assert len(comb5) == len(comb4) + 39 == 531
comb5.to_csv(COMBINED_5_CSV, index=False)

# 3. 5-session LOSO over Variant D's 15 features with elbow factor grid
feats15 = cand_meta["feature_names"]
X = comb5[feats15].copy()
y = comb5["label"].copy()
groups = comb5["session_id"].copy()

grid_results = {}
for factor in ELBOW_FACTORS:
    oof = pd.Series(index=comb5.index, dtype=object)
    for held_out in SESSIONS_5:
        te_mask = groups == held_out
        tr_mask = ~te_mask
        y_tr = y.loc[tr_mask]
        classes = np.array(sorted(y_tr.unique()))
        bal_w = compute_class_weight("balanced", classes=classes, y=y_tr)
        cw = {c: float(w) for c, w in zip(classes, bal_w)}
        cw["elbow"] *= factor

        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(solver="lbfgs", C=0.1, class_weight=cw, max_iter=1000, random_state=42)),
        ])
        pipe.fit(X.loc[tr_mask], y_tr)
        oof.loc[te_mask] = pipe.predict(X.loc[te_mask])

        # Verify factor=1.0 equals class_weight='balanced'
        if factor == 1.0:
            pipe_ref = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(solver="lbfgs", C=0.1, class_weight="balanced", max_iter=1000, random_state=42)),
            ])
            pipe_ref.fit(X.loc[tr_mask], y_tr)
            assert (pipe_ref.predict(X.loc[te_mask]) == oof.loc[te_mask]).all()

    phone4_mask = groups != "original"
    fresh_mask = groups == "fresh_1"

    def metrics(mask):
        yt = y.loc[mask]
        yp = oof.loc[mask].to_numpy()
        recs = recall_score(yt, yp, labels=CLASS_ORDER, average=None, zero_division=0)
        return {
            "n_rows": int(len(yt)),
            "accuracy": float(accuracy_score(yt, yp)),
            "balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
            "per_class_recall": {c: float(r) for c, r in zip(CLASS_ORDER, recs)},
            "n_predicted_elbow": int((yp == "elbow").sum()),
            "confusion_matrix_labels": CLASS_ORDER,
            "confusion_matrix": confusion_matrix(yt, yp, labels=CLASS_ORDER).tolist(),
        }

    grid_results[str(factor)] = {
        "elbow_factor": factor,
        "pooled_4_phone_folds": metrics(phone4_mask),
        "fresh_1_fold": metrics(fresh_mask),
    }

hashes_after = {str(p.relative_to(REPO_ROOT)): sha256(p) for p in PROTECTED}
assert hashes_before == hashes_after

report = {
    "note": "TASK 23 experiment. fresh_1 is NO LONGER an untouched test set after being evaluated inside the 5-session LOSO grid. No model saved.",
    "hashes_unchanged": hashes_before == hashes_after,
    "diagnostic_39_fresh_rows": {"original_v1": diag_orig, "candidate_d15": diag_cand},
    "combined_5sessions_rows": int(len(comb5)),
    "loso_5session_elbow_factor_grid": grid_results,
}
(OUT_DIR / "task23_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

print("hashes_unchanged:", hashes_before == hashes_after)
print("\n=== PART 1: DIAGNOSTIC SUMMARY ===")
for mname, d in [("original_v1", diag_orig), ("candidate_d15", diag_cand)]:
    print(f"  {mname}: pred_elbow={d['n_predicted_elbow']}, >0.80={d['n_confident_gt_0.80']}, <0.60={d['n_marginal_lt_0.60']}, 0.60-0.80={d['n_between_0.60_0.80']}")
    for r in d["rows"]:
        print(f"    rep={r['rep_number']:2d} {r['arm']:5s} true={r['true_class']:14s} P(elbow)={r['prob_elbow']:.4f} P(true)={r['prob_true']:.4f} margin={r['margin_elbow_minus_true']:+.4f}")

print("\n=== PART 3: 5-SESSION LOSO ELBOW FACTOR GRID (C=0.1, Variant D 15 features) ===")
for f_str, res in grid_results.items():
    p4 = res["pooled_4_phone_folds"]
    fr = res["fresh_1_fold"]
    print(f"Factor {f_str:4s} | 4-phone (n=164): acc={p4['accuracy']:.3f}, pred_elbow={p4['n_predicted_elbow']:2d}, recalls={ {k: round(v,3) for k,v in p4['per_class_recall'].items()} }")
    print(f"            | fresh_1 (n= 39): acc={fr['accuracy']:.3f}, pred_elbow={fr['n_predicted_elbow']:2d}, recalls={ {k: round(v,3) for k,v in fr['per_class_recall'].items()} }, CM={fr['confusion_matrix']}")