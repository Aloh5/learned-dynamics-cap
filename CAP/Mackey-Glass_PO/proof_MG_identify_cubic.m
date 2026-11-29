% Run after proof_MG_fixed_parameter.m on the phase-aligned cubic candidate
% (see run_cubic_identification.sh). Both proofs use the same phase condition,
% so if the new ball lies inside the Theorem 6.1 ball (radius 6e-4), uniqueness
% there shows that the two proofs give the same periodic orbit.
here = fileparts(mfilename('fullpath'));
orig = load(fullfile(here,'outputs_fixed_parameter','mg_fixed_parameter_candidate.mat'));
orig_cert = jsondecode(fileread(fullfile(here,'outputs_fixed_parameter','mg_fixed_parameter_certificate.json')));
d = fullfile(here,'outputs_newton_steps_cubic_aligned','step_0');
c = load(fullfile(d,'mg_fixed_parameter_candidate.mat'));
cert = jsondecode(fileread(fullfile(d,'mg_fixed_parameter_certificate.json')));
% The reference frequency only rescales the nonzero rows of F; the zero set and
% the phase slice are unchanged, so it need not agree between the two runs.
assert(cert.proof_success && isequal(orig.phase,c.phase) && orig.phase_target==c.phase_target);
N = (length(orig.u)-1)/2; w = intval('1.01').^abs((-N:N)');
D = abs(intval(c.omega)-intval(orig.omega)) + sum(abs(intval(c.u)-intval(orig.u)).*w);
contained = sup(D + intval(cert.radius_decimal)) < inf(intval(orig_cert.radius_decimal));
fprintf('distance from cubic-proxy center (phase aligned) to Theorem 6.1 center: D in [%.12e, %.12e]; radius %s; contained in 6e-4 ball: %d\n', inf(D), sup(D), cert.radius_decimal, contained);
out = struct('D_lower',inf(D),'D_upper',sup(D),'radius',cert.radius_decimal,'contained_in_theorem_ball',contained,'Y_upper',cert.Y_upper,'Z0_upper',cert.Z0_upper,'C_upper',cert.C_upper,'period_lower',cert.period_lower,'period_upper',cert.period_upper);
fid = fopen(fullfile(here,'outputs_newton_steps_cubic_aligned','identification.json'),'w'); fprintf(fid,'%s',jsonencode(out,PrettyPrint=true)); fclose(fid);
