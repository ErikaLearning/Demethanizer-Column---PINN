function data = denormalizeMinMax(dataNorm, dataMin, dataMax)
    data = ((dataNorm + 1) / 2) .* (dataMax - dataMin) + dataMin;
end