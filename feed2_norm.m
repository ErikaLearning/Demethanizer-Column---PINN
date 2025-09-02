clc; clear;
%% Training dataset
load("stage_3week.mat"); load("FEED_ramp.mat");
%flow  = [kmol/h]
%M= [kmol]
% chemical species order: N, MET, ET, PROP, N-BUT, I-BUT, N-PENT, I-PENT, N-HEX
 %% normalization
[ML2_norm, min_ML1, max_ML1] = normalizeMinMax(ML2);
[MV2_norm, min_MV1, max_MV1] = normalizeMinMax(MV2);
[stage1_liq, min_s1l, max_s1l] = normalizeMinMax(stage1_liq);
[stage2_vap, min_s2v, max_s2v] = normalizeMinMax(stage2_vap);
[flow2, min_f2, max_f2]         = normalizeMinMax(flow2);
[flow3, min_f3, max_f3]         = normalizeMinMax(flow3);
[flow1, min_f1, max_f1]         = normalizeMinMax(flow1);
[stage2_liq, min_s2l, max_s2l]  = normalizeMinMax(stage2_liq);
[stage3_vap, min_s3v, max_s3v]  = normalizeMinMax(stage3_vap);
[Feed2, min_F2, max_F2]         = normalizeMinMax(Feed2);
[flow_feed2, min_ff2, max_ff2]  = normalizeMinMax(flow_feed2);

%% INPUT DATA
flow3=extractdata(flow3);
stage3_vap=extractdata(stage3_vap);
VAP3=flow3(2,:).*stage3_vap;
Feed2=extractdata(Feed2);
zF2=zF2';
inputdata=[t,  Feed2', VAP3']'; %There is no liquid from stage 1
[inputdata, min_in, max_in] = normalizeMinMax(inputdata);
inputdata=dlarray(inputdata, 'CB');
flow3=dlarray(flow3, 'CB');
stage3_vap=dlarray(stage3_vap, 'CB');
flow_feed2=flow_feed2'; flow_feed2=dlarray(flow_feed2, 'CB');
%% Neural Network
inputsize=19; %t, 9 species liquid flow, 9 species vapor flow
outputsize=18; %9 species liquid moles, 9 species vapor moles
hiddenunits=50;
numLayers = 40; 


% Input layer
layers = [featureInputLayer(inputsize, 'Name', 'input')];
% Hidden layers
for i = 2:39
    layers = [layers 
              fullyConnectedLayer(hiddenunits, 'Name', ['fc' num2str(i)]) 
                   tanhLayer('Name', ['tanh' num2str(i)])];
                 % sigmoidLayer('Name', ['sigmoid' num2str(i)]);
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


numinterations=1000;
bestLoss = inf;  
bestNet = net;   

%Training dataset in dlarray

  monitor= trainingProgressMonitor(Metrics=["Loss","LossPDE", "LossDATA", "LR", "GradNorm"]);

%Acceleration del model loss
accFnc= dlaccelerate(@modelLoss); %LOSS FUNCTION

for iteration=1:numinterations
    %differenziazione automatica
    [loss, grad, lossPinn, lossData]=dlfeval(accFnc, net, inputdata,ML2_norm, MV2_norm,stage1_liq, stage2_vap, t,flow2,flow3,flow1,stage2_liq, stage3_vap, Feed2, flow_feed2); 

     if loss < bestLoss
        bestLoss = loss;
        bestNet = net;
     end

     %Adaptive LR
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


 
 
   fprintf("Iterazione %d: loss=%.4e, lossData=%.4e, lossPINN=%.4e, gradNorm=%.4e\n", ...
        iteration, loss, lossData, lossPinn, gradNorm);

    % Monitor
    recordMetrics(monitor, iteration, ...
        Loss=loss, ...
LossPDE=lossPinn, ...
        LossDATA=lossData, ...
        LR=learnrate, ...
        GradNorm=gradNorm); ...
        
end


net = bestNet;
loss=bestLoss;

disp(['MSE tot of training: ', num2str(loss)]);
disp(['MSE PINN of training: ', num2str(lossPinn)]);
disp(['MSE DATA of training: ', num2str(lossData)]);


%% OUTPUT
output=predict(net,inputdata);
NL2=output(1:9,:);
NV2=output(10:18,:);
MV2=extractdata(MV2_norm);
NV2 = extractdata(NV2);
ML2=extractdata(ML2_norm);
NL2 = extractdata(NL2);
stage1_vap = extractdata(stage1_vap);
stage2_vap=extractdata(stage2_vap);
stage2_liq=extractdata(stage2_liq);

%% Denormalize
NL2 = denormalizeMinMax(NL2, min_ML1, max_ML1);
NV2 = denormalizeMinMax(NV2, min_MV1, max_MV1);
ML2 = denormalizeMinMax(ML2, min_ML1, max_ML1);
MV2 = denormalizeMinMax(MV2, min_MV1, max_MV1);
stage2_vap = denormalizeMinMax(stage2_vap, min_s2v, max_s2v);
stage2_liq= denormalizeMinMax(stage2_liq, min_s2l, max_s2l);
inputdata = denormalizeMinMax(inputdata,  min_in, max_in);

%total moles
NLtot = sum(NL2, 1);
NVtot = sum(NV2, 1);
%molar fraction
xV2=NV2./NVtot;
xL2=NL2./NLtot;

%% FIGURES -Vapor
labels = ["N", "MET", "ET", "PROP", "N-BUT", "I-BUT", "N-PENT", "I-PENT", "N-HEX"];
colors = lines(length(labels));  % Colors

for i = 1:9
    figure; 
    hold on;
    
    % PINN
    plot(inputdata(1,:), NV2(i,:), '-', 'LineWidth', 1.5, 'Color', colors(i,:));  
    
    % HYSYS
    plot(inputdata(1,:), MV2(i,:), '--', 'LineWidth', 1.5, 'Color', colors(i,:));  
    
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
    
    %PINN
    plot(inputdata(1,:), NL2(i,:), '-', 'LineWidth', 1.5, 'Color', colors(i,:));  
    
    %HYSYS
    plot(inputdata(1,:), ML2(i,:), '--', 'LineWidth', 1.5, 'Color', colors(i,:));  
    
    xlim([1000 259200]);
    xlabel('[s]');
    ylabel('[kmol]');
    title(sprintf('Liquid - Species %d', i)); % Titolo dinamico
    grid on;
    legend('PINN', 'HYSYS');
    
    hold off;
end
 %% FIGURES - MOLAR FRACTION

% figure;
% subplot(1,2,1);
% hold on;
% for i = 1:length(labels)
%     plot(inputdata(1,:), stage2_vap(i,:), '--', 'LineWidth', 1.5, 'Color', colors(i,:));  % HYSYS
% end
% for i = 1:length(labels)
%     plot(inputdata(1,:), xV2(i,:), '-', 'LineWidth', 1.5, 'Color', colors(i,:));  % PINN
% end
% xlabel('[s]');
% ylabel(' [-]');
% title('Fraz vap');
% grid on;
% 
% subplot(1,2,2);
% hold on;
% for i = 1:length(labels)
%     plot(inputdata(1,:), stage2_liq(i,:), '--', 'LineWidth', 1.5, 'Color', colors(i,:));  % HYSYS
% end
% for i = 1:length(labels)
%     plot(inputdata(1,:), xL2(i,:), '-', 'LineWidth', 1.5, 'Color', colors(i,:));  % PINN
% end
% xlabel('[s]');
% ylabel(' [-]');
% title('Fraz liq');
% grid on;
% 
% % Legenda unica centrata sotto i due grafici
% lgd = legend(labels, 'Orientation', 'horizontal');
% lgd.Position(1:2) = [0.35, 0.02];  % sposta la legenda in basso al centro
% 

%% TRAINING ERROR
labels = ["N", "MET", "ET", "PROP", "N-BUT", "I-BUT", "N-PENT", "I-PENT", "N-HEX"];
err_L_tr = NL2 - ML2;
err_V_tr = NV2 - MV2;

% maeL=mean(abs(err_L_tr.^2),2);
% maeV=mean(abs(err_V_tr.^2),2);
% 
% maeM_L=max(abs(err_L_tr.^2),[],2);
 % maeM_V=max(abs(err_V_tr.^2),[],2);

% for i = 1:length(labels)
%     fprintf("MAE training L (%s): %.2e | V (%s): %.2e\n", labels{i}, maeL(i), labels{i}, maeV(i));
% end

mapeL = mean(abs((err_L_tr) ./ ML2), 2) * 100;
mapeV = mean(abs((err_V_tr) ./ MV2), 2) * 100;
for i = 1:length(labels)
    fprintf("MAPE training L (%s): %.2e | V (%s): %.2e\n", labels{i}, mapeL(i), labels{i}, mapeV(i));
end




%% LOSS FUNCTION
function [loss, grad, lossPinn, lossData]=modelLoss(net, inputdata,ML2_norm, MV2_norm,stage1_liq, stage2_vap, t,flow2,flow3,flow1,stage2_liq, stage3_vap, Feed2, flow_feed2);

% inputdata=[t,flow1,flow2,stage2_liq, stage2_vap, REFLUX]';
% inputdata=dlarray(inputdata, 'CB');

[lossPinn, NV, NL]= pinnsLoss(net, inputdata,ML2_norm, MV2_norm,stage1_liq, stage2_vap, t,flow2,flow3,flow1,stage2_liq, stage3_vap, Feed2, flow_feed2);
% lossCONV_Pinn = CONVloss(xL, xV);

output = forward(net, inputdata); %tx20
NL=output(1:9,:); 
NV=output(10:18,:);


RDATA_V=NV-MV2_norm;
RDATA_L=NL-ML2_norm;
lossData = mean((RDATA_V).^2, 'all')+mean((RDATA_L).^2, 'all');



%Total loss and gradients
loss=lossData+lossPinn;
grad=dlgradient(loss, net.Learnables);
end


%% PINN loss function
function [lossPinn, NV, NL]= pinnsLoss(net, inputdata,ML_norm, MV_norm,stage1_liq, stage2_vap, t,flow2,flow3,flow1,stage2_liq, stage3_vap, Feed2, flow_feed2);
%T learned from network
N = forward(net, inputdata); %tx9
NL=N(1:9,:); 
NV=N(10:18,:);



dNVdt = zeros(size(NV), 'like', NV);
dNLdt = zeros(size(NL), 'like', NL);

% First order derivatives
for i = 1:9
    dv = dlgradient(sum(NV, 'all'), inputdata, 'EnableHigherDerivatives', true);
    dNVdt(i,:)=dv(1,:);
    dl = dlgradient(sum(NL, 'all'), inputdata, 'EnableHigherDerivatives', true);
    dNLdt(i,:)=dl(1,:);
end


%residual
 B=inputdata(11:19,:)-flow2(2,:).*stage2_vap-flow2(1,:).*stage2_liq + inputdata(2:10,:); 
R=dNVdt+dNLdt-B;


% MSE
lossPinn = mean(R.^2, 'all');  



end