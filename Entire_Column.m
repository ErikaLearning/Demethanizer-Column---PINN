clc; clear;
%% Training dataset
load("stage_3week.mat"); load("FEED_ramp.mat");
%flow  = [kmol/h]
%M= [kmol]
% chemical species order: N, MET, ET, PROP, N-BUT, I-BUT, N-PENT, I-PENT, N-HEX


dist=VTESTA-REFLUX; dist=dlarray(dist, 'CB');
 %% normalization
[Feed2, min_flow1, max_flow1] = normalizeMinMax(Feed2);
[Feed8, min_flow3, max_flow3] = normalizeMinMax(Feed8);
[Feed26, min_flow2, max_flow2] = normalizeMinMax(Feed26);
[REFLUX, min_s1l, max_s1l] = normalizeMinMax(REFLUX);
[VTESTA, min_s2v, max_s2v] = normalizeMinMax(VTESTA);
[NGL, min_s1v, max_s1v] = normalizeMinMax(NGL);

%% INPUT
Feed2=extractdata(Feed2);
Feed8=extractdata(Feed8);
Feed26=extractdata(Feed26);
inputdata=[t, Feed2', Feed8', Feed26']';
[inputdata, min_in, max_in] = normalizeMinMax(inputdata);
inputdata=dlarray(inputdata, 'CB');
Feed2=dlarray(Feed2, 'CB');
Feed8=dlarray(Feed8, 'CB');
Feed26=dlarray(Feed26, 'CB');
%% Neural Network

inputsize=28; %t + (3 flow x 9 species)
outputsize=27; %R, VTESTA, NGL
hiddenunits=60;
numLayers = 45; 


% Input layer
layers = [featureInputLayer(inputsize, 'Name', 'input')];
% Hidden layers
for i = 2:numLayers-1
    layers = [layers 
              fullyConnectedLayer(hiddenunits, 'Name', ['fc' num2str(i)]) 
                   tanhLayer('Name', ['tanh' num2str(i)])];
                      % reluLayer('Name', ['relu' num2str(i)])];
                  % geluLayer('Name', ['gelu' num2str(i)])];
end


% Output layer
layers = [layers 
          fullyConnectedLayer(outputsize, 'Name', 'output')]; 

%Deep learning net
net = dlnetwork(layers);
 % deepNetworkDesigner(net)


%% Train the NN
%with ADAM optimizer
%ADAM hyperparameter
learnrate=1e-3;
meanp=[]; %mean term
vp=[]; %variance term

%Adaptive LR
minLR = 1e-5;
maxLR = 1e-3;
bestLossPinn = inf;
patience = 100;
noImprovementCount = 0;
improvementStreak = 0;


numinterations=10000;
bestLoss = inf;  
bestNet = net;   


%training progress plot
 monitor= trainingProgressMonitor(Metrics=["Loss","LossDATA", "LossPDE","GradNorm", "LR"]);


%Acceleration del model loss
accFnc= dlaccelerate(@modelLoss);

for iteration=1:numinterations
  
    [loss, grad, lossData,lossPinn]=dlfeval(accFnc, net, inputdata,ML1, MV1,stage1_liq,stage1_vap, t,flow1,flow2,stage2_liq, stage2_vap, REFLUX, VTESTA, ...
        ML2, MV2,flow3, stage3_vap, Feed2, ...
        ML8, MV8,stage7_liq, stage9_vap,flow8,flow9,flow7,stage8_liq, stage8_vap, Feed8, ...
        ML26, MV26,stage25_liq, stage27_vap,flow26,flow27,flow25,stage26_liq, stage26_vap, Feed26, ...
        MRV,MRL,BUP, NGL, REB, dist); 

     if loss < bestLoss
        bestLoss = loss;
        bestNet = net;
     end

% Adaptive LR
       if loss < bestLoss - 1e-10  
    bestLoss = loss;
    noImprovementCount = 0;
    improvementStreak = improvementStreak + 1;

    if improvementStreak >= patience
        learnrate = min(maxLR, learnrate * 1.25);
        improvementStreak = 0;  

    end

else
    noImprovementCount = noImprovementCount + 1;
    improvementStreak = 0;

    if noImprovementCount >= patience
        learnrate = max(minLR, learnrate * 0.75);
        noImprovementCount = 0;  

    end
       end


    %update the model
     [net,meanp,vp]=adamupdate(net,grad,meanp,vp, iteration, learnrate);


  

gradNorm = 0;
for i = 1:height(grad)
    AA = grad.Value{i};  
    if isnumeric(AA) && ~isempty(AA)
        gradNorm = gradNorm + sum(AA.^2, 'all');
    end
end
gradNorm = sqrt(gradNorm);



  fprintf("Iterazione %d: loss=%.4e, lossData=%.4e, lossPINN=%.4e, gradNorm=%.4e\n", ...
        iteration, loss, lossData, lossPinn, gradNorm);

    % monitor
    Metrics(monitor, iteration, ...
        Loss=loss, ...
LossPDE=lossPinn, ...
        LossDATA=lossData, ...
        GradNorm=gradNorm, ...
          LR=learnrate); ...
          
end


net = bestNet;
loss=bestLoss;

disp(['MSE tot in training: ', num2str(loss)]);
disp(['MSE PINN in training: ', num2str(lossPinn)]);
disp(['MSE DATA in training: ', num2str(lossData)]);


%% OUTPUT
output=predict(net,inputdata);
R=output(1:9,:); 
V=output(10:18,:);
L=output(19:27,:); 
VTESTA=extractdata(VTESTA);
REFLUX = extractdata(REFLUX);
NGL=extractdata(NGL);
 


%% DENORMALIZE
REFLUX = denormalizeMinMax(REFLUX, min_s1l, max_s1l);
VTESTA = denormalizeMinMax(VTESTA, min_s2v, max_s2v);
NGL= denormalizeMinMax(NGL, min_s1v, max_s1v);
inputdata = denormalizeMinMax(inputdata,  min_in, max_in);
R = denormalizeMinMax(R, min_s1l, max_s1l);
V = denormalizeMinMax(V, min_s2v, max_s2v);
L= denormalizeMinMax(L, min_s1v, max_s1v);

%% FIGURES -REFLUX  
D=V-R;

labels = ["N", "MET", "ET", "PROP", "N-BUT", "I-BUT", "N-PENT", "I-PENT", "N-HEX"];
colors = lines(length(labels));  % Colors

for i = 1:9
    figure; 
    hold on;
    
    % PINN
    plot(inputdata(1,:), R(i,:), '-', 'LineWidth', 1.5, 'Color', colors(i,:));  
    
    % HYSYS
    plot(inputdata(1,:), REFLUX(i,:), '--', 'LineWidth', 1.5, 'Color', colors(i,:));  
    
    xlim([1000 259200]);
    xlabel('[s]');
    ylabel('[kmol]');
    title(sprintf('REFLUX - Species %d', i)); 
    grid on;
    legend('PINN', 'HYSYS');
    
    hold off;
end

%% FIGURES - HEAD VAPOR

for i = 1:9
    figure; 
    hold on;
    
    % PINN
    plot(inputdata(1,:), V(i,:), '-', 'LineWidth', 1.5, 'Color', colors(i,:));  
    
    % HYSYS
    plot(inputdata(1,:), VTESTA(i,:), '--', 'LineWidth', 1.5, 'Color', colors(i,:));  
    
    xlim([1000 259200]);
    xlabel('[s]');
    ylabel('[kmol]');
    title(sprintf('HEAD VAPOR - Species %d', i)); 
    grid on;
    legend('PINN', 'HYSYS');
    
    hold off;
end

%% FIGURES - BOTTOM LIQUID FLOW

for i = 1:9
    figure;
    hold on;
    
    % PINN
    plot(inputdata(1,:), L(i,:), '-', 'LineWidth', 1.5, 'Color', colors(i,:));  
    
    % HYSYS
    plot(inputdata(1,:), NGL(i,:), '--', 'LineWidth', 1.5, 'Color', colors(i,:));  
    
    xlim([1000 259200]);
    xlabel('[s]');
    ylabel('[kmol]');
    title(sprintf('NGL - Species %d', i)); 
    grid on;
    legend('PINN', 'HYSYS');
    
    hold off;
end

%% FIGURES- DISTILLATE

for i = 1:9
    figure; 
    hold on;
    
    % PINN
    plot(inputdata(1,:), D(i,:), '-', 'LineWidth', 1.5, 'Color', colors(i,:));  
    
    % HYSYS
    plot(inputdata(1,:), dist(i,:), '--', 'LineWidth', 1.5, 'Color', colors(i,:));  
    
    xlabel('[s]');
    ylabel('[kmol]');
    title(sprintf('DISTILLATE - Species %d', i)); 
    grid on;
    legend('PINN', 'HYSYS');
    
    hold off;
end

%% TRAINING ERROR

labels = ["N", "MET", "ET", "PROP", "N-BUT", "I-BUT", "N-PENT", "I-PENT", "N-HEX"];
err_L_tr = L - NGL;
err_V_tr = V - VTESTA;
err_R_tr = R - REFLUX;
err_D_tr = D - dist;

mapeL = mean(abs((err_L_tr) ./ NGL), 2) * 100;
mapeV = mean(abs((err_V_tr) ./ VTESTA), 2) * 100;
mapeR = mean(abs((err_R_tr) ./ REFLUX), 2) * 100;
mapeD = mean(abs((err_D_tr) ./ dist), 2) * 100;

for i = 1:length(labels)
    fprintf("MAPE training NGL (%s): %.2e | VTESTA (%s): %.2e | REFLUX (%s): %.2e | DIST (%s): %.2e\n", labels{i}, mapeL(i), labels{i}, mapeV(i), labels{i}, mapeR(i), labels{i}, mapeD(i));
end

%% LOSS FUNCTION
function [loss, grad, lossData, lossPinn]=modelLoss(net, inputdata,ML1, MV1,stage1_liq,stage1_vap, t,flow1,flow2,stage2_liq, stage2_vap, REFLUX, VTESTA, ...
        ML2, MV2,flow3, stage3_vap, Feed2, ...
        ML8, MV8,stage7_liq, stage9_vap,flow8,flow9,flow7,stage8_liq, stage8_vap, Feed8, ...
        ML26, MV26,stage25_liq, stage27_vap,flow26,flow27,flow25,stage26_liq, stage26_vap, Feed26, ...
        MRV,MRL,BUP, NGL, REB, dist)


[lossPinn]= pinnsLoss(net, inputdata, ML1, MV1,stage1_liq,stage1_vap, t,flow1,flow2,stage2_liq, stage2_vap, REFLUX, VTESTA, ...
        ML2, MV2,flow3, stage3_vap, Feed2, ...
        ML8, MV8,stage7_liq, stage9_vap,flow8,flow9,flow7,stage8_liq, stage8_vap, Feed8, ...
        ML26, MV26,stage25_liq, stage27_vap,flow26,flow27,flow25,stage26_liq, stage26_vap, Feed26, ...
        MRV,MRL,BUP, NGL, REB, dist);

output = forward(net, inputdata); 
REFLUX_d=output(1:9,:); 
VTESTA_d=output(10:18,:);
NGL_d=output(19:27,:); 
% Dd=VTESTA_d-REFLUX_d;


RDATA=REFLUX_d-REFLUX;
VDATA=VTESTA_d-VTESTA;
NDATA=NGL_d-NGL;
%DDATA=Dd-dist;
lossData = mean((RDATA).^2, 'all')+mean((VDATA).^2, 'all')+mean((NDATA).^2, 'all'); %+mean((DDATA).^2, 'all');


%Total loss and gradients
loss=lossPinn+lossData;
grad=dlgradient(loss, net.Learnables);
end


%% PINN loss function
function [lossPinn]= pinnsLoss(net, inputdata, ML1, MV1,stage1_liq,stage1_vap, t,flow1,flow2,stage2_liq, stage2_vap, REFLUX, VTESTA, ...
        ML2, MV2,flow3, stage3_vap, Feed2, ...
        ML8, MV8,stage7_liq, stage9_vap,flow8,flow9,flow7,stage8_liq, stage8_vap, Feed8, ...
        ML26, MV26,stage25_liq, stage27_vap,flow26,flow27,flow25,stage26_liq, stage26_vap, Feed26, ...
        MRV,MRL,BUP, NGL, REB, dist);

output = forward(net, inputdata); %tx9
R=output(1:9,:); 
V=output(10:18,:);
L=output(19:27,:); 


res=Feed2+Feed8+Feed26+R-V-L;
%D=V-R;

% MSE
lossPinn = mean(res.^2, 'all');

end


 

