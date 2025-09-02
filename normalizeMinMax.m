function [dataNorm, dataMin, dataMax] = normalizeMinMax(data)
    dataMin = min(data, [], 2);  % min per variabile
    dataMax = max(data, [], 2);
    % Evita divisione per zero in caso di variabili costanti
    range = dataMax - dataMin;
    range(range == 0) = 1;
    dataNorm = 2 * ( (data - dataMin) ./ range ) - 1;
end
