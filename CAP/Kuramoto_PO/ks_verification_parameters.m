function [inu,iell,configuration,condition_cap,peak] = ks_verification_parameters(length_stored)
% The stored dyadic length selects the exact physical parameter.
switch length_stored
    case 22
        iell = intval(22);
        inu = (intval('pi')/iell)^2;
        configuration = [160,40,160,60,1,6421];
        condition_cap = 2485;
        peak = 7;
    case 18.2
        iell = intval('18.2');
        inu = (intval('pi')/iell)^2;
        configuration = [48,40,64,60,1,1941];
        condition_cap = 29;
        peak = 6;
    case 9.023989115
        inu = intval('0.1212');
        iell = intval('pi')/sqrt(inu);
        configuration = [64,16,96,24,0,2065];
        condition_cap = 24;
        peak = 3;
    otherwise
        error('Stored length is outside the verification configurations.');
end
end
