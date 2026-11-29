% Interval enclosure of the distance, in the weighted l1 proof norm, from
% the frozen station candidate (before symmetry projection) to each proof
% center, together with the symmetry-projection part. Uses INTLAB.
script_directory = fileparts(mfilename('fullpath'));
frozen = load(fullfile(script_directory,'outputs_sensor_proof','sensor_frozen_candidate.mat'));
centers = {fullfile(script_directory,'outputs_newton_steps_160x60','step_2','ks_neumann_cap_candidate.mat'), ...
           fullfile(script_directory,'outputs_newton_steps_160x60','step_3','ks_neumann_cap_candidate.mat'), ...
           fullfile(script_directory,'outputs_sensor_proof','ks_neumann_cap_candidate.mat')};
iq = intval('pi')/intval(22); inu = iq^2; ipi = intval('pi');
C0 = frozen.velocity_time_fourier; M0 = (size(C0,1)-1)/2; K0 = size(C0,2);
f0 = (2*ipi/intval(frozen.period))/inu;
% real coefficients of the frozen candidate in the scaled variable v=u/q
R0 = intval(zeros(2*M0+1,K0));
R0(1,:) = intval(real(C0(M0+1,:)))/iq;
R0(2:M0+1,:) = 2*intval(real(C0(M0+2:end,:)))/iq;
R0(M0+2:end,:) = -2*intval(imag(C0(M0+2:end,:)))/iq;
odd = false(2*M0+1,K0); harm = [0,1:M0,1:M0]';
for n = 1:2*M0+1, for k = 1:K0, odd(n,k) = mod(harm(n)+k,2)==1; end, end
projection_part = sum(abs(R0(odd)));
results = struct('center',{},'D_lower',{},'D_upper',{},'projection_lower',{},'projection_upper',{},'frequency_part_upper',{});
for c = 1:numel(centers)
    cen = load(centers{c}); Cc = cen.velocity_time_fourier; Mc = (size(Cc,1)-1)/2; Kc = size(Cc,2);
    fc = intval(double(cen.frequency))/inu;
    Rc = intval(zeros(2*Mc+1,Kc));
    Rc(1,:) = intval(real(Cc(Mc+1,:)))/iq;
    Rc(2:Mc+1,:) = 2*intval(real(Cc(Mc+2:end,:)))/iq;
    Rc(Mc+2:end,:) = -2*intval(imag(Cc(Mc+2:end,:)))/iq;
    % embed the frozen candidate in the center's truncation
    E = intval(zeros(2*Mc+1,Kc));
    E(1,1:K0) = R0(1,:); E(2:M0+1,1:K0) = R0(2:M0+1,:); E(Mc+2:Mc+M0+1,1:K0) = R0(M0+2:end,:);
    D = abs(f0-fc) + sum(abs(E-Rc),'all');
    results(c).center = centers{c}; results(c).D_lower = inf(D); results(c).D_upper = sup(D);
    results(c).projection_lower = inf(projection_part); results(c).projection_upper = sup(projection_part);
    results(c).frequency_part_upper = sup(abs(f0-fc));
    results(c).center_period = double(cen.period); results(c).newton_corrections = double(cen.newton_corrections);
    fprintf('%s: D in [%.12g, %.12g], |df| <= %.6e, projection part in [%.6e, %.6e]\n', centers{c}, inf(D), sup(D), sup(abs(f0-fc)), inf(projection_part), sup(projection_part));
end
fid = fopen(fullfile(script_directory,'outputs_sensor_proof','candidate_distance_enclosures.json'),'w');
fprintf(fid,'%s',jsonencode(results,PrettyPrint=true)); fclose(fid);
