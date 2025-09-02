clc; clear;
%% Training dataset
load("stage_3week.mat"); load("FEED_ramp.mat");
%flow  = [kmol/h]
%M= [kmol]
% chemical species order: N, MET, ET, PROP, N-BUT, I-BUT, N-PENT, I-PENT, N-HEX
 %% normalization
[ML1_norm, min_ML1, max_ML1] = normalizeMinMax(ML1);
[MV1_norm, min_MV1, max_MV1] = normalizeMinMax(MV1);
[flow1, min_flow1, max_flow1] = normalizeMinMax(flow1);
[flow2, min_flow2, max_flow2] = normalizeMinMax(flow2);
[stage1_liq, min_s1l, max_s1l] = normalizeMinMax(stage1_liq);
[stage2_vap, min_s2v, max_s2v] = normalizeMinMax(stage2_vap);
[REFLUX_norm, min_reflux, max_reflux] = normalizeMinMax(REFLUX);
[stage1_vap, min_s1v, max_s1v] = normalizeMinMax(stage1_vap);
[VTESTA, min_vtesta, max_vtesta] = normalizeMinMax(VTESTA);

%% input

flow2=extractdata(flow2);
stage2_vap=extractdata(stage2_vap);
VAP2=flow2(2,:).*stage2_vap;
REFLUX_norm=extractdata(REFLUX_norm);
inputdata=[t, REFLUX_norm', VAP2']';
[inputdata, min_in, max_in] = normalizeMinMax(inputdata);
inputdata=dlarray(inputdata, 'CB');
flow2=dlarray(flow2, 'CB');
stage2_vap=dlarray(stage2_vap, 'CB');

%% Neural Network
inputsize=19; %t, 9 species liquid flow, 9 species vapor flow
outputsize=18; %9 species liquid moles, 9 species vapor moles
hiddenunits=50;
numLayers = 40; 


% Input layer
layers = [featureInputLayer(inputsize, 'Name', 'input')];
% Hidden layers
for i = 2:numLayers-1
    layers = [layers 
              fullyConnectedLayer(hiddenunits, 'Name', ['fc' num2str(i)]) 
                  tanhLayer('Name', ['tanh' num2str(i)])];
                    %reluLayer('Name', ['relu' num2str(i)])];
                  % geluLayer('Name', ['gelu' num2str(i)])];
end


% Output layer
layers = [layers 
          fullyConnectedLayer(outputsize, 'Name', 'output')]; 

%Deep learning net
net = dlnetwork(layers);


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
patience = 50;
noImprovementCount = 0;
improvementStreak = 0;


numinterations=1000;
bestLoss = inf; 
bestNet = net;  


%training progress plot
 monitor= trainingProgressMonitor(Metrics=["Loss","LossPDE", "LossDATA", "GradNorm"]);


%Acceleration del model loss
accFnc= dlaccelerate(@modelLoss); %LOSS FUNCTION

for iteration=1:numinterations
    %differenziazione automatica
    [loss, grad, lossPinn, lossData]=dlfeval(accFnc, net, inputdata,ML1_norm, MV1_norm,stage1_liq,stage1_vap, t,flow1,flow2,stage2_liq, stage2_vap, REFLUX, VTESTA); 

     if loss < bestLoss
        bestLoss = loss;
        bestNet = net;
     end

% Adaptive LR
       if lossPinn < bestLossPinn - 1e-10  
    bestLossPinn = lossPinn;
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



   fprintf("Iterazione %d: loss=%.4e, lossPinn=%.4e, lossData=%.4e, gradNorm=%.4e\n", ...
        iteration, loss, lossPinn, lossData, gradNorm);

    % Monitor
    recordMetrics(monitor, iteration, ...
        Loss=loss, ...
        LossPDE=lossPinn, ...
        LossDATA=lossData, ...
        GradNorm=gradNorm); ...
      
end


net = bestNet;
loss=bestLoss;

disp(['MSE tot of training: ', num2str(loss)]);
disp(['MSE PINN of training: ', num2str(lossPinn)]);
disp(['MSE DATA of training: ', num2str(lossData)]);



%% OUTPUT
output=predict(net,inputdata);
NL1=output(1:9,:);
NV1=output(10:18,:);
MV1=extractdata(MV1_norm);
NV1 = extractdata(NV1);
ML1=extractdata(ML1_norm);
NL1 = extractdata(NL1);
stage1_vap = extractdata(stage1_vap);
stage1_liq = extractdata(stage1_liq);


%% DENORMALIZE
NL1 = denormalizeMinMax(NL1, min_ML1, max_ML1);
NV1 = denormalizeMinMax(NV1, min_MV1, max_MV1);
ML1 = denormalizeMinMax(ML1, min_ML1, max_ML1);
MV1 = denormalizeMinMax(MV1, min_MV1, max_MV1);
stage1_vap = denormalizeMinMax(stage1_vap, min_s1v, max_s1v);
stage1_liq= denormalizeMinMax(stage1_liq, min_s1l, max_s1l);
inputdata = denormalizeMinMax(inputdata,  min_in, max_in);

%total moles
NLtot = sum(NL1, 1);
NVtot = sum(NV1, 1);
%molar fraction
xV1=NV1./NVtot;
xL1=NL1./NLtot;

%%  FIGURES - VAPOR
labels = ["N", "MET", "ET", "PROP", "N-BUT", "I-BUT", "N-PENT", "I-PENT", "N-HEX"];
colors = lines(length(labels));  % Colors

for i = 1:9
    figure; 
    hold on;
    
    % PINN
    plot(inputdata(1,:), NV1(i,:), '-', 'LineWidth', 1.5, 'Color', colors(i,:));  
    
    % HYSYS
    plot(inputdata(1,:), MV1(i,:), '--', 'LineWidth', 1.5, 'Color', colors(i,:));  
    
    
    xlim([120 259200]);
    xlabel('[s]');
    ylabel('[kmol]');
    title(sprintf('Vapor - Species %d', i)); 
    grid on;
    legend('PINN', 'HYSYS');
    
    hold off;
end

%% FIGURES -LIQUID

for i = 1:9
    figure; 
    hold on;
    
    %PINN
    plot(inputdata(1,:), NL1(i,:), '-', 'LineWidth', 1.5, 'Color', colors(i,:));  
    
    % HYSYS
    plot(inputdata(1,:), ML1(i,:), '--', 'LineWidth', 1.5, 'Color', colors(i,:));  
    
  xlim([500 259200]);
    xlabel('[s]');
    ylabel('[kmol]');
    title(sprintf('Liquid - Species %d', i)); 
    grid on;
    legend('PINN', 'HYSYS');
    
    hold off;
end

%% FIGURE - MOLAR FRACTION
% subplot(1,4,3);
% hold on;
% for i = 1:length(labels)
%     plot(inputdata(1,:), stage1_vap(i,:), '--', 'LineWidth', 1.5, 'Color', colors(i,:));  % HYSYS
% end
% for i = 1:length(labels)
%     plot(inputdata(1,:), xV1(i,:), '-', 'LineWidth', 1.5, 'Color', colors(i,:));  % PINN
% end
% xlabel('[s]');
% ylabel(' [-]');
% title('Fraz vap');
% grid on;
% 
% 
% 
% % Legenda unica centrata sotto i due grafici
% lgd = legend(labels, 'Orientation', 'horizontal');
% lgd.Position(1:2) = [0.35, 0.02];  % sposta la legenda in basso al centro


%% TRAINING ERROR
labels = ["N", "MET", "ET", "PROP", "N-BUT", "I-BUT", "N-PENT", "I-PENT", "N-HEX"];
err_L_tr = NL1 -ML1;
err_V_tr = NV1 - MV1;

% maeL=mean(abs(err_L_tr.^2),2);
% maeV=mean(abs(err_V_tr.^2),2);

% maeM_L=max(abs(err_L_tr.^2),[],2);
% maeM_V=max(abs(err_V_tr.^2),[],2);

mapeL = mean(abs((err_L_tr) ./ ML1), 2) * 100;
mapeV = mean(abs((err_V_tr) ./ MV1), 2) * 100;

for i = 1:length(labels)
    fprintf("MAPE training L (%s): %.2e | V (%s): %.2e\n", labels{i}, mapeL(i), labels{i}, mapeV(i));
end


%% LOSS FUNCTION
function [loss, grad, lossPinn, lossData]=modelLoss(net, inputdata,ML1_norm, MV1_norm,stage1_liq,stage1_vap, t,flow1,flow2,stage2_liq, stage2_vap, REFLUX, VTESTA)


[lossPinn, NV, NL]= pinnsLoss(net, inputdata, flow1,flow2,stage1_liq, stage2_vap, REFLUX, stage1_vap, VTESTA);


output = forward(net, inputdata);
NL=output(1:9,:); 
NV=output(10:18,:);


RDATA_V=NV-MV1_norm;
RDATA_L=NL-ML1_norm;
lossData = mean((RDATA_V).^2, 'all')+mean((RDATA_L).^2, 'all');


%Total loss and gradients
loss=lossPinn+lossData;
grad=dlgradient(loss, net.Learnables);
end


%% PINN loss function
function [lossPinn, NV, NL]= pinnsLoss(net, inputdata, flow1,flow2,stage1_liq, stage2_vap, REFLUX, stage1_vap, VTESTA)
N = forward(net, inputdata); 
NL=N(1:9,:); 
NV=N(10:18,:);



% First order derivatives
dNVdt = zeros(size(NV), 'like', NV);
dNLdt = zeros(size(NL), 'like', NL);


for i = 1:9
    dv = dlgradient(sum(NV, 'all'), inputdata, 'EnableHigherDerivatives', true);
    dNVdt(i,:)=dv(1,:);
    dl = dlgradient(sum(NL, 'all'), inputdata, 'EnableHigherDerivatives', true);
    dNLdt(i,:)=dl(1,:);
end



%residual
 B=inputdata(11:19,:)-flow1(2,:).*stage1_vap+inputdata(2:10,:); 
 % B=flow2(2,:).*inputdata(2:10,:)-VTESTA+REFLUX;
R=dNVdt+dNLdt-B;


% MSE
lossPinn = mean(R.^2, 'all');  


end


 






