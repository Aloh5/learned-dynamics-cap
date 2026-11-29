% proof_KS_candidate_distance.m for any domain length. Environment variables:
%   KS_DIST_FROZEN     frozen candidate (.mat)
%   KS_DIST_CENTERS    proof centers, colon-separated .mat files
%   KS_DIST_OUT        output .json
%   KS_DIST_SYMMETRIC  1 to project onto the n+k even subspace, else 0
frozen = load(getenv('KS_DIST_FROZEN'));
centers = strsplit(getenv('KS_DIST_CENTERS'),':');
symmetric = strcmp(getenv('KS_DIST_SYMMETRIC'),'1');
cen1 = load(centers{1}); ell_double = double(cen1.interval_length);
if abs(ell_double-22) < 1e-12, iell = intval(22); inu = (intval('pi')/iell)^2;
elseif abs(ell_double-pi/sqrt(0.1212)) < 1e-8, inu = intval('0.1212');
else, iell = intval(sprintf('%.15g',ell_double)); inu = (intval('pi')/iell)^2; end
iq = sqrt(inu); ipi = intval('pi');
C0 = frozen.velocity_time_fourier; M0 = (size(C0,1)-1)/2; K0 = size(C0,2);
f0 = (2*ipi/intval(frozen.period))/inu;
R0 = intval(zeros(2*M0+1,K0)); R0(1,:) = intval(real(C0(M0+1,:)))/iq;
R0(2:M0+1,:) = 2*intval(real(C0(M0+2:end,:)))/iq; R0(M0+2:end,:) = -2*intval(imag(C0(M0+2:end,:)))/iq;
harm = [0,1:M0,1:M0]'; odd = false(2*M0+1,K0);
for n = 1:2*M0+1, for k = 1:K0, odd(n,k) = mod(harm(n)+k,2)==1; end, end
projection_part = sum(abs(R0(odd))); if ~symmetric, projection_part = intval(0); end
results = struct('center',{},'D_lower',{},'D_upper',{},'projection_lower',{},'projection_upper',{},'frequency_part_upper',{},'center_period',{},'newton_corrections',{});
for c = 1:numel(centers)
    cen = load(centers{c}); Cc = cen.velocity_time_fourier; Mc = (size(Cc,1)-1)/2; Kc = size(Cc,2);
    fc = intval(double(cen.frequency))/inu;
    Rc = intval(zeros(2*Mc+1,Kc)); Rc(1,:) = intval(real(Cc(Mc+1,:)))/iq;
    Rc(2:Mc+1,:) = 2*intval(real(Cc(Mc+2:end,:)))/iq; Rc(Mc+2:end,:) = -2*intval(imag(Cc(Mc+2:end,:)))/iq;
    E = intval(zeros(2*Mc+1,Kc)); E(1,1:K0) = R0(1,:); E(2:M0+1,1:K0) = R0(2:M0+1,:); E(Mc+2:Mc+M0+1,1:K0) = R0(M0+2:end,:);
    D = abs(f0-fc) + sum(abs(E-Rc),'all');
    results(c) = struct('center',centers{c},'D_lower',inf(D),'D_upper',sup(D),'projection_lower',inf(projection_part),'projection_upper',sup(projection_part), ...
        'frequency_part_upper',sup(abs(f0-fc)),'center_period',double(cen.period),'newton_corrections',double(cen.newton_corrections));
    fprintf('%s: D in [%.12g, %.12g], |df| <= %.6e, projection part <= %.6e\n', centers{c}, inf(D), sup(D), sup(abs(f0-fc)), sup(projection_part));
end
fid = fopen(getenv('KS_DIST_OUT'),'w'); fprintf(fid,'%s',jsonencode(results,PrettyPrint=true)); fclose(fid);
