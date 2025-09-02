 clc; clear;

data = readmatrix('FEED2.csv');  % legge tutto il file CSV come matrice numerica                   % estrae la prima colonna e la assegna alla variabile t
flow_feed2=data(:,2);
zF2=data(:,3:11);
% feed2=flow_feed2.*z;

data = readmatrix('VTESTA.csv');  % legge tutto il file CSV come matrice numerica                   % estrae la prima colonna e la assegna alla variabile t
flow_VTESTA=data(:,2); %flow=flow vap
zVTESTA=data(:,3:11);

data = readmatrix('REFLUX.csv');  % legge tutto il file CSV come matrice numerica                   % estrae la prima colonna e la assegna alla variabile t
flow_REFLUX=data(:,2); %flow=flow vap
zREFLUX=data(:,3:11);

data = readmatrix('FEED8.csv');  % legge tutto il file CSV come matrice numerica                   % estrae la prima colonna e la assegna alla variabile t
flow_feed8=data(:,2); %flow=flow vap
zF8=data(:,3:11);

data = readmatrix('FEED26.csv');  % legge tutto il file CSV come matrice numerica                   % estrae la prima colonna e la assegna alla variabile t
flow_feed26=data(:,2); %flow=flow vap
zF26=data(:,3:11);

data = readmatrix('NGL.csv');  % legge tutto il file CSV come matrice numerica                   % estrae la prima colonna e la assegna alla variabile t
flow_NGL=data(:,20); %flow=flow vap
zNGL=data(:,2:10);

data = readmatrix('BOILUP.csv');  % legge tutto il file CSV come matrice numerica                   % estrae la prima colonna e la assegna alla variabile t
flow_BUP=data(:,21); %flow=flow vap
zBUP=data(:,11:19);

data = readmatrix('TOREB.csv');  % legge tutto il file CSV come matrice numerica                   % estrae la prima colonna e la assegna alla variabile t
flow_2REB=data(:,20); %flow=flow vap
z2REB=data(:,2:10);

MR=readmatrix('M30-R.csv');
MR=MR(:,6:7);
MRL = MR(:,1) .* zNGL;
MRV = MR(:,2) .* zBUP;

TOREB=flow_2REB.*z2REB;
Feed2=flow_feed2.*zF2;
Feed8=flow_feed8.*zF8;
Feed26=flow_feed26.*zF26;
VTESTA=flow_VTESTA.*zVTESTA;
REFLUX=flow_REFLUX.*zREFLUX;
NGL=flow_NGL.*zNGL;
BUP=flow_BUP.*zBUP;
REB=flow_2REB.*z2REB;

TOREB=TOREB';
REFLUX=REFLUX';
VTESTA=VTESTA';
Feed2=Feed2';
Feed8=Feed8';
Feed26=Feed26';
NGL=NGL';
REB=REB';
BUP=BUP';
MRL=MRL'; MRV=MRV';
flow_2REB=flow_2REB';

TOREB=dlarray(TOREB, 'CB');
REFLUX=dlarray(REFLUX, 'CB');
NGL=dlarray(NGL, 'CB');
REB=dlarray(REB, 'CB');
BUP=dlarray(BUP, 'CB');
VTESTA=dlarray(VTESTA, 'CB');
Feed2=dlarray(Feed2, 'CB');
Feed8=dlarray(Feed8, 'CB');
Feed26=dlarray(Feed26, 'CB');
MRL=dlarray(MRL, 'CB');
MRV=dlarray(MRV, 'CB');


save('FEED_ramp.mat')