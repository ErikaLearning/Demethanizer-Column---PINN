clc; clear;

% Dataset
M = readmatrix('M1-9.csv');
M1 = M(:,2:3); M2 = M(:,4:5); M3 = M(:,6:7); M4 = M(:,8:9);
M5 = M(:,10:11); M6 = M(:,12:13); M7 = M(:,14:15); M8 = M(:,16:17); M9 = M(:,18:19);

M = readmatrix('M20-29.csv');
M20 = M(:,2:3); M21 = M(:,4:5); M22 = M(:,6:7); M23 = M(:,8:9);
M24 = M(:,10:11); M25 = M(:,12:13); M26 = M(:,14:15); M27 = M(:,16:17);
M28 = M(:,18:19); M29 = M(:,20:21);

M = readmatrix('M30-R.csv');
M30 = M(:,2:3);

% Stages
data = readmatrix('STAGE1.csv'); t = data(:,1); flow1 = data(:,20:21); stage1_liq = data(:,2:10); stage1_vap = data(:,11:19);
data = readmatrix('stage2.csv'); flow2 = data(:,20:21); stage2_liq = data(:,2:10); stage2_vap = data(:,11:19);
data = readmatrix('stage3.csv'); flow3 = data(:,20:21); stage3_liq = data(:,2:10); stage3_vap = data(:,11:19);
data = readmatrix('stage4.csv'); flow4 = data(:,20:21); stage4_liq = data(:,2:10); stage4_vap = data(:,11:19);
data = readmatrix('stage5.csv'); flow5 = data(:,20:21); stage5_liq = data(:,2:10); stage5_vap = data(:,11:19);
data = readmatrix('stage6.csv'); flow6 = data(:,20:21); stage6_liq = data(:,2:10); stage6_vap = data(:,11:19);
data = readmatrix('stage7.csv'); flow7 = data(:,20:21); stage7_liq = data(:,2:10); stage7_vap = data(:,11:19);
data = readmatrix('stage8.csv'); flow8 = data(:,20:21); stage8_liq = data(:,2:10); stage8_vap = data(:,11:19);
data = readmatrix('stage9.csv'); flow9 = data(:,20:21); stage9_liq = data(:,2:10); stage9_vap = data(:,11:19);
data = readmatrix('stage13.csv'); flow13 = data(:,20:21); stage13_liq = data(:,2:10); stage13_vap = data(:,11:19);
data = readmatrix('stage14.csv'); flow14 = data(:,20:21); stage14_liq = data(:,2:10); stage14_vap = data(:,11:19);
data = readmatrix('stage27.csv'); flow27 = data(:,20:21); stage27_liq = data(:,2:10); stage27_vap = data(:,11:19);
data = readmatrix('stage26.csv'); flow26 = data(:,20:21); stage26_liq = data(:,2:10); stage26_vap = data(:,11:19);
data = readmatrix('stage25.csv'); flow25 = data(:,20:21); stage25_liq = data(:,2:10); stage25_vap = data(:,11:19);
data = readmatrix('stage30.csv'); flow30 = data(:,20:21); stage30_liq = data(:,2:10); stage30_vap = data(:,11:19);

% Moltiplicazione
ML1 = M1(:,1) .* stage1_liq;  MV1 = M1(:,2) .* stage1_vap;
ML2 = M2(:,1) .* stage2_liq;  MV2 = M2(:,2) .* stage2_vap;
ML3 = M3(:,1) .* stage3_liq;  MV3 = M3(:,2) .* stage3_vap;
ML4 = M4(:,1) .* stage4_liq;  MV4 = M4(:,2) .* stage4_vap;
ML5 = M5(:,1) .* stage5_liq;  MV5 = M5(:,2) .* stage5_vap;
ML6 = M6(:,1) .* stage6_liq;  MV6 = M6(:,2) .* stage6_vap;
ML7 = M7(:,1) .* stage7_liq;  MV7 = M7(:,2) .* stage7_vap;
ML8 = M8(:,1) .* stage8_liq;  MV8 = M8(:,2) .* stage8_vap;
ML9 = M9(:,1) .* stage9_liq;  MV9 = M9(:,2) .* stage9_vap;
ML13 = M(:,1) .* stage13_liq; MV13 = M(:,2) .* stage13_vap;
ML14 = M(:,1) .* stage14_liq; MV14 = M(:,2) .* stage14_vap;
ML25 = M25(:,1) .* stage25_liq; MV25 = M25(:,2) .* stage25_vap;
ML26 = M26(:,1) .* stage26_liq; MV26 = M26(:,2) .* stage26_vap;
ML27 = M27(:,1) .* stage27_liq; MV27 = M27(:,2) .* stage27_vap;
ML30 = M30(:,1) .* stage30_liq; MV30 = M30(:,2) .* stage30_vap;



% Trasposizioni
inputdata = t';
flow1 = flow1'; flow2 = flow2'; flow3 = flow3'; flow4 = flow4';
flow7 = flow7'; flow8 = flow8'; flow9 = flow9';
flow13 = flow13'; flow14 = flow14'; flow25 = flow25';
flow26 = flow26'; flow27 = flow27'; flow30 = flow30';

stage1_liq = stage1_liq'; stage1_vap = stage1_vap';
stage2_liq = stage2_liq'; stage2_vap = stage2_vap';
stage3_liq = stage3_liq'; stage3_vap = stage3_vap';
stage4_liq = stage4_liq'; stage4_vap = stage4_vap';
stage7_liq = stage7_liq'; stage7_vap = stage7_vap';
stage8_liq = stage8_liq'; stage8_vap = stage8_vap';
stage9_liq = stage9_liq'; stage9_vap = stage9_vap';
stage13_liq = stage13_liq'; stage13_vap = stage13_vap';
stage14_liq = stage14_liq'; stage14_vap = stage14_vap';
stage25_liq = stage25_liq'; stage25_vap = stage25_vap';
stage26_liq = stage26_liq'; stage26_vap = stage26_vap';
stage27_liq = stage27_liq'; stage27_vap = stage27_vap';
stage30_liq = stage30_liq'; stage30_vap = stage30_vap';

% dlarray conversioni
ML1 = dlarray(ML1.', 'CB'); MV1 = dlarray(MV1.', 'CB');
ML2 = dlarray(ML2.', 'CB'); MV2 = dlarray(MV2.', 'CB');
ML3 = dlarray(ML3.', 'CB'); MV3 = dlarray(MV3.', 'CB');
ML4 = dlarray(ML4.', 'CB'); MV4 = dlarray(MV4.', 'CB');
ML5 = dlarray(ML5.', 'CB'); MV5 = dlarray(MV5.', 'CB');
ML6 = dlarray(ML6.', 'CB'); MV6 = dlarray(MV6.', 'CB');
ML7 = dlarray(ML7.', 'CB'); MV7 = dlarray(MV7.', 'CB');
ML8 = dlarray(ML8.', 'CB'); MV8 = dlarray(MV8.', 'CB');
ML9 = dlarray(ML9.', 'CB'); MV9 = dlarray(MV9.', 'CB');
ML13 = dlarray(ML13.', 'CB'); MV13 = dlarray(MV13.', 'CB');
ML14 = dlarray(ML14.', 'CB'); MV14 = dlarray(MV14.', 'CB');
ML25 = dlarray(ML25.', 'CB'); MV25 = dlarray(MV25.', 'CB');
ML26 = dlarray(ML26.', 'CB'); MV26 = dlarray(MV26.', 'CB');
ML27 = dlarray(ML27.', 'CB'); MV27 = dlarray(MV27.', 'CB');
ML30 = dlarray(ML30.', 'CB'); MV30 = dlarray(MV30.', 'CB');




% flow e stage dlarray
flow1 = dlarray(flow1, 'CB'); flow2 = dlarray(flow2, 'CB');
flow3 = dlarray(flow3, 'CB'); flow4 = dlarray(flow4, 'CB');
flow7 = dlarray(flow7, 'CB'); flow8 = dlarray(flow8, 'CB');
flow9 = dlarray(flow9, 'CB'); flow13 = dlarray(flow13, 'CB');
flow14 = dlarray(flow14, 'CB'); flow25 = dlarray(flow25, 'CB');
flow26 = dlarray(flow26, 'CB'); flow27 = dlarray(flow27, 'CB');
flow30 = dlarray(flow30, 'CB');

stage1_liq = dlarray(stage1_liq, 'CB'); stage1_vap = dlarray(stage1_vap, 'CB');
stage2_liq = dlarray(stage2_liq, 'CB'); stage2_vap = dlarray(stage2_vap, 'CB');
stage3_liq = dlarray(stage3_liq, 'CB'); stage3_vap = dlarray(stage3_vap, 'CB');
stage4_liq = dlarray(stage4_liq, 'CB'); stage4_vap = dlarray(stage4_vap, 'CB');
stage7_liq = dlarray(stage7_liq, 'CB'); stage7_vap = dlarray(stage7_vap, 'CB');
stage8_liq = dlarray(stage8_liq, 'CB'); stage8_vap = dlarray(stage8_vap, 'CB');
stage9_liq = dlarray(stage9_liq, 'CB'); stage9_vap = dlarray(stage9_vap, 'CB');
stage13_liq = dlarray(stage13_liq, 'CB'); stage13_vap = dlarray(stage13_vap, 'CB');
stage14_liq = dlarray(stage14_liq, 'CB'); stage14_vap = dlarray(stage14_vap, 'CB');
stage25_liq = dlarray(stage25_liq, 'CB'); stage25_vap = dlarray(stage25_vap, 'CB');
stage26_liq = dlarray(stage26_liq, 'CB'); stage26_vap = dlarray(stage26_vap, 'CB');
stage27_liq = dlarray(stage27_liq, 'CB'); stage27_vap = dlarray(stage27_vap, 'CB');
stage30_liq = dlarray(stage30_liq, 'CB'); stage30_vap = dlarray(stage30_vap, 'CB');

% Salvataggio
save('stage_3week.mat');
