clc; clear;
%% Training dataset
load("stage_3week.mat"); load("FEED_ramp.mat");
%flow  = [kmol/h]
%M= [kmol]
% chemical species order: N, MET, ET, PROP, N-BUT, I-BUT, N-PENT, I-PENT, N-HEX
 %% normalization
 [MRL_norm, min_ML1, max_ML1] = normalizeMinMax(MRL);
[MRV_norm, min_MV1, max_MV1] = normalizeMinMax(MRV);
[BUP, min_flow1, max_flow1] = normalizeMinMax(BUP);
[NGL, min_flow2, max_flow2] = normalizeMinMax(NGL);
[REB, min_s1l, max_s1l] = normalizeMinMax(REB);

%% INPUT
TOREB=extractdata(TOREB);
inputdata=[t, TOREB']';
[inputdata, min_in, max_in] = normalizeMinMax(inputdata);
inputdata=dlarray(inputdata, 'CB');
stage30_liq=dlarray(stage30_liq, 'CB');
flow30=dlarray(flow30, 'CB');
stage30_liq=dlarray(stage30_liq, 'CB');
MRV_norm=dlarray(MRV_norm, 'CB');
MRL_norm =dlarray(MRL_norm, 'CB');
NGL=dlarray(NGL, 'CB');
REB=dlarray(REB, 'CB');
BUP=dlarray(BUP, 'CB');

%% Neural Network
inputsize=10; %t, 9 species liquid flow
outputsize=18; %9 species liquid moles, 9 species vapor moles
hiddenunits=50;
numLayers = 40; 

layers = [featureInputLayer(inputsize, 'Name', 'input')];
% Hidden layers
for i = 2:39
    layers = [layers 
              fullyConnectedLayer(hiddenunits, 'Name', ['fc' num2str(i)]) 
                    tanhLayer('Name', ['tanh' num2str(i)])];
                 % sigmoidLayer('Name', ['sigmoid' num2str(i)]);
                %reluLayer('Name', ['relu' num2str(i)])];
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
bestLoss = inf;  % inizializza con valore alto
bestNet = net;   % inizializza rete migliore


%training progress plot
 monitor= trainingProgressMonitor(Metrics=["Loss","LossPDE", "LossDATA", "LossK", "GradNorm"]);


%Acceleration del model loss
accFnc= dlaccelerate(@modelLoss); 

for iteration=1:numinterations
    [loss, grad, lossPinn, lossData]=dlfeval(accFnc,net, inputdata,MRV_norm,MRL_norm,BUP, NGL, REB, t);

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

    %monitor
    recordMetrics(monitor, iteration, ...
        Loss=loss, ...
        LossPDE=lossPinn, ...
        LossDATA=lossData, ...
        GradNorm=gradNorm); ...
      
end


net = bestNet;
loss=bestLoss;

disp(['MSE tot in training: ', num2str(loss)]);
disp(['MSE PINN in training: ', num2str(lossPinn)]);
disp(['MSE DATA in training: ', num2str(lossData)]);



%% OUTPUT
output=predict(net,inputdata);
NLreb=output(1:9,:);
NVreb=output(10:18,:);
MRL=extractdata(MRL_norm);
MRV=extractdata(MRV_norm);
NVreb = extractdata(NVreb);
NLreb = extractdata(NLreb);
stage30_liq = extractdata(stage30_liq);
BUP = extractdata(BUP);

zBUP=zBUP'; zNGL=zNGL';

%% DENORMALIZE
NLreb = denormalizeMinMax(NLreb, min_ML1, max_ML1);
NVreb = denormalizeMinMax(NVreb, min_MV1, max_MV1);
MRL = denormalizeMinMax(MRL, min_ML1, max_ML1);
MRV = denormalizeMinMax(MRV, min_MV1, max_MV1);
BUP = denormalizeMinMax(BUP, min_flow1, max_flow1);
NGL = denormalizeMinMax(NGL, min_flow2, max_flow2);
REB = denormalizeMinMax(REB, min_s1l, max_s1l);
inputdata = denormalizeMinMax(inputdata,  min_in, max_in);
%total moles
NLtot = sum(NLreb, 1);
NVtot = sum(NVreb, 1);
%molar fraction
xVreb=NVreb./NVtot;
xLreb=NLreb./NLtot;

%% FIGURES - VAPOR
labels = ["N", "MET", "ET", "PROP", "N-BUT", "I-BUT", "N-PENT", "I-PENT", "N-HEX"];
colors = lines(length(labels));  % Colors

for i = 1:9
    figure; 
    hold on;
    
    % PINN
    plot(inputdata(1,:), NVreb(i,:), '-', 'LineWidth', 1.5, 'Color', colors(i,:));  
    
    %HYSYS
    plot(inputdata(1,:), MRV(i,:), '--', 'LineWidth', 1.5, 'Color', colors(i,:));  
    
      xlim([2000 259200]);
    xlabel('[s]');
    ylabel('[kmol]');
    title(sprintf('Vapor - Species %d', i)); 
    grid on;
    legend('PINN', 'HYSYS');
    
    hold off;
end

%% FIGURES - LIQUID

for i = 1:9
    figure; 
    hold on;
    
    %PINN
    plot(inputdata(1,:), NLreb(i,:), '-', 'LineWidth', 1.5, 'Color', colors(i,:));  
    
    % HYSYS
    plot(inputdata(1,:), MRL(i,:), '--', 'LineWidth', 1.5, 'Color', colors(i,:));  
    
      xlim([2000 259200]);
    xlabel('[s]');
    ylabel('[kmol]');
    title(sprintf('Liquid - Species %d', i)); % Titolo dinamico
    grid on;
    legend('PINN', 'HYSYS');
    
    hold off;
end
%% FIGURES - MOLAR FRACTION
% subplot( 1,4,3);
% hold on;
% for i = 1:length(labels)
%     plot(inputdata(1,:), zBUP(i,:), '--', 'LineWidth', 1.5, 'Color', colors(i,:));  % HYSYS
% end
% for i = 1:length(labels)
%     plot(inputdata(1,:), xVreb(i,:), '-', 'LineWidth', 1.5, 'Color', colors(i,:));  % PINN
% end
% xlabel('[s]');
% ylabel(' [-]');
% title('Fraz vap');
% grid on;
% 
% subplot(1,4,4);
% hold on;
% for i = 1:length(labels)
%     plot(inputdata(1,:), zNGL(i,:), '--', 'LineWidth', 1.5, 'Color', colors(i,:));  % HYSYS
% end
% for i = 1:length(labels)
%     plot(inputdata(1,:), xLreb(i,:), '-', 'LineWidth', 1.5, 'Color', colors(i,:));  % PINN
% end
% xlabel('[s]');
% ylabel(' [-]');
% title('Fraz liq');
% grid on;
% 
% 
% % Legenda unica centrata sotto i due grafici
% lgd = legend(labels, 'Orientation', 'horizontal');
% lgd.Position(1:2) = [0.35, 0.02];  % sposta la legenda in basso al centro


%% TRAINING ERROR
labels = ["N", "MET", "ET", "PROP", "N-BUT", "I-BUT", "N-PENT", "I-PENT", "N-HEX"];
err_L_tr = NLreb -MRL;
err_V_tr = NVreb - MRV;

% maeL=mean(abs(err_L_tr.^2),2);
% maeV=mean(abs(err_V_tr.^2),2);

% maeM_L=max(abs(err_L_tr.^2),[],2);
% maeM_V=max(abs(err_V_tr.^2),[],2);

mapeL = mean(abs((err_L_tr) ./ MRL), 2) * 100;
mapeV = mean(abs((err_V_tr) ./ MRV), 2) * 100;

for i = 1:length(labels)
    fprintf("MAPE training L (%s): %.2e | V (%s): %.2e\n", labels{i}, mapeL(i), labels{i}, mapeV(i));
end

%% LOSS FUNCTION
function [loss, grad, lossPinn, lossData]=modelLoss(net, inputdata,MRV_norm,MRL_norm,BUP, NGL, REB, t);


[lossPinn, NV, NL]= pinnsLoss(net, inputdata,BUP, NGL, REB, t);

output = forward(net, inputdata); 
NL=output(1:9,:); 
NV=output(10:18,:);


RDATA_V=NV-MRV_norm;
RDATA_L=NL-MRL_norm;
lossData = mean((RDATA_V).^2, 'all')+mean((RDATA_L).^2, 'all');


%Total loss and gradients
loss=lossPinn+lossData;
grad=dlgradient(loss, net.Learnables);
end


%% PINN loss function
function [lossPinn, NV, NL]= pinnsLoss(net, inputdata,BUP, NGL, REB, t);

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
 B=inputdata(2:10,:)-NGL-BUP;
R=dNVdt+dNLdt-B;


% MSE
lossPinn = mean(R.^2, 'all');  


end


 




