clc; clear;
%% Training dataset
load("stage_3week.mat"); load("FEED_ramp.mat");
%flow  = [kmol/h]
%M= [kmol]
% chemical species order: N, MET, ET, PROP, N-BUT, I-BUT, N-PENT, I-PENT, N-HEX
 %% normalization
[ML3_norm, min_ML1, max_ML1] = normalizeMinMax(ML1);
[MV3_norm, min_MV1, max_MV1] = normalizeMinMax(MV1);
[flow4, min_flow1, max_flow1] = normalizeMinMax(flow4);
[flow3, min_flow3, max_flow3] = normalizeMinMax(flow3);
[flow2, min_flow2, max_flow2] = normalizeMinMax(flow2);
[stage3_liq, min_s3l, max_s3l] = normalizeMinMax(stage3_liq);
[stage2_liq, min_s1l, max_s1l] = normalizeMinMax(stage2_liq);
[stage3_vap, min_s2v, max_s2v] = normalizeMinMax(stage3_vap);
[stage4_vap, min_s1v, max_s1v] = normalizeMinMax(stage4_vap);

%% inputdata
flow2=extractdata(flow2);
stage2_liq=extractdata(stage2_liq);
LIQ2=flow2(1,:).*stage2_liq;
flow4=extractdata(flow4);
stage4_vap=extractdata(stage4_vap);
VAP4=flow4(2,:).*stage4_vap;
inputdata=[t, LIQ2', VAP4']';
[inputdata, min_in, max_in] = normalizeMinMax(inputdata);
inputdata=dlarray(inputdata, 'CB');
flow2=dlarray(flow2, 'CB');
stage2_liq=dlarray(stage2_liq, 'CB');
flow4=dlarray(flow4, 'CB');
stage4_vap=dlarray(stage4_vap, 'CB');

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
                  % reluLayer('Name', ['relu' num2str(i)])];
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
% minLR = 1e-5;
% maxLR = 1e-3;
% bestLossPinn = inf;
% patience = 50;
% noImprovementCount = 0;
% improvementStreak = 0;


numinterations=1000;
bestLoss = inf;  
bestNet = net;   


%training progress plot
 monitor= trainingProgressMonitor(Metrics=["Loss","LossPDE", "LossDATA", "GradNorm"]);


%Acceleration del model loss
accFnc= dlaccelerate(@modelLoss); 

for iteration=1:numinterations
    %differenziazione automatica
    [loss, grad, lossPinn, lossData]=dlfeval(accFnc, net, inputdata,ML3_norm, MV3_norm,stage3_liq,stage3_vap, t,flow2,flow4,flow3,stage2_liq, stage4_vap); 

     if loss < bestLoss
        bestLoss = loss;
        bestNet = net;
     end
 
% Adaptive LR
%        if lossPinn < bestLossPinn - 1e-10  % usa una tolleranza piccola per stabilità numerica
%     bestLossPinn = lossPinn;
%     noImprovementCount = 0;
%     improvementStreak = improvementStreak + 1;
% 
%     if improvementStreak >= patience
%         % Aumenta LR di un quarto
%         learnrate = min(maxLR, learnrate * 1.25);
%         improvementStreak = 0;  % resetta
% 
%     end
% 
% else
%     noImprovementCount = noImprovementCount + 1;
%     improvementStreak = 0;
% 
%     if noImprovementCount >= patience
%         % Riduci LR di un quarto
%         learnrate = max(minLR, learnrate * 0.75);
%         noImprovementCount = 0;  % resetta
% 
%     end
%        end

    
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


%% output
output=predict(net,inputdata);
NL3=output(1:9,:);
NV3=output(10:18,:);
MV3=extractdata(MV3_norm);
NV3 = extractdata(NV3);
ML3=extractdata(ML3_norm);
NL3= extractdata(NL3);
stage3_vap = extractdata(stage3_vap);
stage3_liq = extractdata(stage3_liq);

%% denormalize
NL3 = denormalizeMinMax(NL3, min_ML1, max_ML1);
NV3 = denormalizeMinMax(NV3, min_MV1, max_MV1);
ML3 = denormalizeMinMax(ML3, min_ML1, max_ML1);
MV3 = denormalizeMinMax(MV3, min_MV1, max_MV1);
stage3_vap = denormalizeMinMax(stage3_vap, min_s2v, max_s2v);
stage3_liq= denormalizeMinMax(stage3_liq, min_s3l, max_s3l);
inputdata = denormalizeMinMax(inputdata,  min_in, max_in);

%total moles
NLtot = sum(NL3, 1);
NVtot = sum(NV3, 1);

%molar fraction
xV3=NV3./NVtot;
xL3=NL3./NLtot;

%% FIGURES - Vapor
labels = ["N", "MET", "ET", "PROP", "N-BUT", "I-BUT", "N-PENT", "I-PENT", "N-HEX"];
colors = lines(length(labels));  % Colors

for i = 1:9
    figure; 
    hold on;
    
    % PINN
    plot(inputdata(1,:), NV3(i,:), '-', 'LineWidth', 1.5, 'Color', colors(i,:));  
    
    % HYSYS
    plot(inputdata(1,:), MV3(i,:), '--', 'LineWidth', 1.5, 'Color', colors(i,:));  
    
      xlim([1000 259200]);
    xlabel('[s]');
    ylabel('[kmol]');
    title(sprintf('Vapor - Species %d', i)); 
    grid on;
    legend('PINN', 'HYSYS');
    
    hold off;
end

%% FIGURES -Liquid

for i = 1:9
    figure; 
    hold on;
    
    % PINN
    plot(inputdata(1,:), NL3(i,:), '-', 'LineWidth', 1.5, 'Color', colors(i,:));  
    
    % HYSYS
    plot(inputdata(1,:), ML3(i,:), '--', 'LineWidth', 1.5, 'Color', colors(i,:));  
    
    xlim([1000 259200]);
    xlabel('[s]');
    ylabel('[kmol]');
    title(sprintf('Liquid - Species %d', i)); % Titolo dinamico
    grid on;
    legend('PINN', 'HYSYS');
    
    hold off;
end
%% FIGURES - Molar fraction

% subplot(1,4,3);
% hold on;
% for i = 1:length(labels)
%     plot(inputdata(1,:), stage3_vap(i,:), '--', 'LineWidth', 1.5, 'Color', colors(i,:));  % HYSYS
% end
% for i = 1:length(labels)
%     plot(inputdata(1,:), xV3(i,:), '-', 'LineWidth', 1.5, 'Color', colors(i,:));  % PINN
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

% 
%% TRAINING ERROR

labels = ["N", "MET", "ET", "PROP", "N-BUT", "I-BUT", "N-PENT", "I-PENT", "N-HEX"];
err_L_tr = NL3 -ML3;
err_V_tr = NV3 - MV3;

% maeL=mean(abs(err_L_tr.^2),2);
% maeV=mean(abs(err_V_tr.^2),2);

mapeL = mean(abs((err_L_tr) ./ ML3), 2) * 100;
mapeV = mean(abs((err_V_tr) ./ MV3), 2) * 100;

for i = 1:length(labels)
    fprintf("MAPE training L (%s): %.2e | V (%s): %.2e\n", labels{i}, mapeL(i), labels{i}, mapeV(i));
end


%% LOSS FUNCTION
function [loss, grad, lossPinn, lossData]=modelLoss(net, inputdata,ML3_norm, MV3_norm,stage3_liq,stage3_vap, t,flow2,flow4,flow3,stage2_liq, stage4_vap)


[lossPinn, NV, NL]= pinnsLoss(net, inputdata,stage3_liq,stage3_vap, t,flow2,flow4,flow3,stage2_liq, stage4_vap);
% lossCONV_Pinn = CONVloss(xL, xV);

output = forward(net, inputdata); %tx20
NL=output(1:9,:); 
NV=output(10:18,:);


RDATA_V=NV-MV3_norm;
RDATA_L=NL-ML3_norm;
lossData = mean((RDATA_V).^2, 'all')+mean((RDATA_L).^2, 'all');

%Total loss and gradients
loss=lossPinn+lossData;
grad=dlgradient(loss, net.Learnables);
end


%% PINN loss function
function [lossPinn, NV, NL]= pinnsLoss(net, inputdata,stage3_liq,stage3_vap, t,flow2,flow4,flow3,stage2_liq, stage4_vap);
%T learned from network
N = forward(net, inputdata); %tx9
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
 B=inputdata(2:10,:)-flow3(1,:).*stage3_liq+inputdata(11:19,:)-stage3_vap.*flow3(2,:);
 % B=liq_in-liq3+vap_in-vap3
R=dNVdt+dNLdt-B;


% MSE
lossPinn = mean(R.^2, 'all');  


end


 






