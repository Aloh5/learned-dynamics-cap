% proof_KS_candidate_distance.m for any domain length. Environment variables:
%   KS_DIST_FROZEN     frozen candidate (.mat)
%   KS_DIST_CENTERS    proof centers, colon-separated .mat files
%   KS_DIST_OUT        output .json
%   KS_DIST_SYMMETRIC  1 to project onto the n+k even subspace, else 0
frozen = load(getenv('KS_DIST_FROZEN'));
centers = strsplit(getenv('KS_DIST_CENTERS'),':');
symmetric = strcmp(getenv('KS_DIST_SYMMETRIC'),'1');
cen1 = load(centers{1}); ell_double = double(cen1.interval_length);
[inu,~,configuration] = ks_verification_parameters(ell_double);
assert(symmetric==logical(configuration(5)));
iq = sqrt(inu); ipi = intval('pi');
C0 = frozen.velocity_time_fourier; M0 = (size(C0,1)-1)/2; K0 = size(C0,2);
assert(isequal(size(C0),[2*M0+1,K0]) && all(isfinite(C0(:))) && frozen.period>0);
f0 = (2*ipi/intval(frozen.period))/inu;
R0 = proof_real_coefficients(C0,iq);
% The original distance code reads the nonnegative FFT rows as the
% canonical real polynomial. Also enclose the exact real part of the
% stored, slightly nonconjugate FFT array used by inverse FFT evaluation.
Cmid = intval(real(C0(M0+2:end,:)));
Cneg = intval(real(flipud(C0(1:M0,:))));
Smid = intval(imag(C0(M0+2:end,:)));
Sneg = intval(imag(flipud(C0(1:M0,:))));
R0_average = R0;
R0_average(2:M0+1,:) = (Cmid+Cneg)/iq;
R0_average(M0+2:end,:) = (Sneg-Smid)/iq;
reality_part = sum(sum(abs((Cmid-Cneg)/iq)+abs((Smid+Sneg)/iq)));
harm = [0,1:M0,1:M0]'; odd = mod(harm+(1:K0),2)==1;
projection_part = intval(0);
if symmetric, projection_part = sum(abs(R0(odd))); end
results = struct([]);
for c = 1:numel(centers)
    cen = load(centers{c});
    assert(cen.interval_length==ell_double);
    dirname = fileparts(centers{c});
    endpoints = load(fullfile(dirname,'ks_verification_endpoints.mat'));
    cert = endpoints.certificate;
    assert(cert.frequency==cen.frequency && cert.newton_corrections==cen.newton_corrections);
    Cc = cen.velocity_time_fourier; Mc = (size(Cc,1)-1)/2; Kc = size(Cc,2);
    assert(isequal(size(Cc),[2*configuration(3)+1,configuration(4)]) && all(isfinite(Cc(:))));
    if symmetric
        [k,n] = meshgrid(1:Kc,-Mc:Mc);
        Cc(mod(k+n,2)~=0)=0;
    end
    Cc(Mc+1,:) = real(Cc(Mc+1,:));
    Cc(1:Mc,:) = conj(flipud(Cc(Mc+2:end,:)));
    scan = load(fullfile(dirname,'ks_neumann_fourier_proof_data.mat'), ...
        'projected_velocity_time_fourier','source_frequency','source_interval_length');
    assert(scan.source_frequency==cen.frequency && scan.source_interval_length==ell_double ...
        && isequal(Cc,scan.projected_velocity_time_fourier));
    r = intval(cert.radius_decimal);
    fc = intval(cen.frequency)/inu;
    Rc = proof_real_coefficients(Cc,iq);
    M = max(M0,Mc); K = max(K0,Kc);
    candidate = pad_real_coefficients(Rc,M,K);
    d_frequency = abs(f0-fc);
    D = d_frequency + sum(sum(abs(pad_real_coefficients(R0,M,K)-candidate)));
    D_average = d_frequency + sum(sum(abs(pad_real_coefficients(R0_average,M,K)-candidate)));
    results(c).center = centers{c};
    results(c).newton_corrections = double(cen.newton_corrections);
    results(c).center_period = double(cen.period);
    results(c).D = [inf(D),sup(D)];
    results(c).D_real_ifft = [inf(D_average),sup(D_average)];
    results(c).projection_part = [inf(projection_part),sup(projection_part)];
    results(c).reality_convention_difference = [inf(reality_part),sup(reality_part)];
    results(c).frequency_part = [inf(d_frequency),sup(d_frequency)];
    if cert.pde_proof_success
        results(c).approximation_error = [max(0,inf(D-r)),sup(D+r)];
        results(c).approximation_error_real_ifft = [max(0,inf(D_average-r)),sup(D_average+r)];
    end
    fprintf('%s: D in [%.17g, %.17g], projection part <= %.17g\n', ...
        centers{c},inf(D),sup(D),sup(projection_part));
end
fid = fopen(getenv('KS_DIST_OUT'),'w'); fprintf(fid,'%s',jsonencode(results)); fclose(fid);
save([getenv('KS_DIST_OUT'),'.mat'],'-v7','results');

function R = proof_real_coefficients(C,q)
M = (size(C,1)-1)/2;
R = [intval(real(C(M+1,:)))/q;2*intval(real(C(M+2:end,:)))/q; ...
    -2*intval(imag(C(M+2:end,:)))/q];
end

function padded = pad_real_coefficients(R,M,K)
m = (size(R,1)-1)/2;
k = size(R,2);
padded = intval(zeros(2*M+1,K));
padded(1:m+1,1:k) = R(1:m+1,:);
padded(M+2:M+m+1,1:k) = R(m+2:end,:);
end
