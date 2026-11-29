% Compare a frozen real-Fourier source with one or more executed MG centers.
source = load(getenv('MG_DIST_SOURCE'));
centers = strsplit(getenv('MG_DIST_CENTERS'),pathsep);
a = source.candidate_real_fourier(:);
S = (numel(a)-1)/2;
positive = (a(2:2:end)-1i*a(3:2:end))/2;
original = [conj(flipud(positive));a(1);positive];
exact_period_frequency = 20*intval('pi')/intval(source.period_candidate_physical);
stored_frequency = intval(2*pi/(.1*source.period_candidate_physical));
results = struct([]);
for j = 1:numel(centers)
    file = fullfile(centers{j},'mg_fixed_parameter_candidate.mat');
    candidate = load(file);
    endpoint = load(fullfile(centers{j},'mg_verification_endpoints.mat'));
    certificate = endpoint.cert;
    assert(candidate.newton_steps==certificate.true_system_newton_steps);
    assert(isequal(candidate.phase,endpoint.phase_row) && ...
        candidate.phase_target==endpoint.phase_target && ...
        candidate.reference_omega==endpoint.reference_frequency);
    N = (numel(candidate.u)-1)/2;
    M = max(N,S);
    weights = intval('1.01').^abs((-M:M).');
    source_pad = intval([zeros(M-S,1);original;zeros(M-S,1)]);
    center_pad = intval([zeros(M-N,1);candidate.u;zeros(M-N,1)]);
    waveform = sum(abs(source_pad-center_pad).*weights);
    D_exact_period = waveform+abs(intval(candidate.omega)-exact_period_frequency);
    D_dyadic = waveform+abs(intval(candidate.omega)-stored_frequency);
    results(j).center = file;
    results(j).steps = double(candidate.newton_steps);
    results(j).D_exact_period = [inf(D_exact_period),sup(D_exact_period)];
    results(j).D_dyadic_frequency = [inf(D_dyadic),sup(D_dyadic)];
    results(j).waveform_part = [inf(waveform),sup(waveform)];
    results(j).source_exact_period_frequency = [inf(exact_period_frequency),sup(exact_period_frequency)];
    results(j).source_dyadic_frequency = sup(stored_frequency);
    if certificate.proof_success
        r = intval(certificate.radius_decimal);
        results(j).approximation_error_exact_period = [max(0,inf(D_exact_period-r)),sup(D_exact_period+r)];
        results(j).approximation_error_dyadic_frequency = [max(0,inf(D_dyadic-r)),sup(D_dyadic+r)];
    end
end
fname = getenv('MG_DIST_OUT');
fid = fopen(fname,'w'); fprintf(fid,'%s',jsonencode(results)); fclose(fid);
save([fname,'.mat'],'-v7','results');
