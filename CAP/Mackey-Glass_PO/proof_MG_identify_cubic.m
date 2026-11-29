% Run after proof_MG_fixed_parameter.m on the phase-aligned cubic candidate
% (see run_cubic_identification.sh). Both proofs use the same phase condition,
% so if the new ball lies inside the Theorem 6.1 ball (radius 6e-4), uniqueness
% there shows that the two proofs give the same periodic orbit.
here = fileparts(mfilename('fullpath'));
orig_dir = getenv('MG_CAP_REFERENCE_DIR');
if isempty(orig_dir), orig_dir=fullfile(here,'outputs_fixed_parameter'); end
d = getenv('MG_FIXED_CAP_OUTPUT_DIR');
if isempty(d), d=fullfile(here,'outputs_newton_steps_cubic_aligned','step_0'); end
orig = load(fullfile(orig_dir,'mg_fixed_parameter_candidate.mat'));
orig_cert = jsondecode(fileread(fullfile(orig_dir,'mg_fixed_parameter_certificate.json')));
c = load(fullfile(d,'mg_fixed_parameter_candidate.mat'));
cert = jsondecode(fileread(fullfile(d,'mg_fixed_parameter_certificate.json')));
for key={'feedback','damping','delay','exponent','nu','norm'}
    assert(isequal(orig_cert.(key{1}),cert.(key{1})));
end
% The reference frequency only rescales the nonzero rows of F; the zero set and
% the phase slice are unchanged, so it need not agree between the two runs.
assert(orig_cert.proof_success && cert.proof_success && isequal(orig.phase,c.phase) && orig.phase_target==c.phase_target);
N = (length(orig.u)-1)/2; w = intval('1.01').^abs((-N:N)');
D = abs(intval(c.omega)-intval(orig.omega)) + sum(abs(intval(c.u)-intval(orig.u)).*w);
inclusion = D + intval(cert.radius_decimal);
original_radius = intval(orig_cert.radius_decimal);
contained = sup(inclusion)<inf(original_radius);
fprintf('distance from cubic-proxy center (phase aligned) to Theorem 6.1 center: D in [%.12e, %.12e]; radius %s; contained in 6e-4 ball: %d\n', inf(D), sup(D), cert.radius_decimal, contained);
out = struct('D_lower',inf(D),'D_upper',sup(D), 'radius',cert.radius_decimal,'contained_in_theorem_ball',contained, ...
    'containment_upper',sup(inclusion),'original_radius_lower',inf(original_radius), ...
    'identical_phase_row_and_target',true,'original_reference_frequency',orig.reference_omega, ...
    'aligned_reference_frequency',c.reference_omega,'Y_upper',cert.Y_upper,'Z0_upper',cert.Z0_upper,'C_upper',cert.C_upper,'period_lower',cert.period_lower,'period_upper',cert.period_upper);
fid = fopen(fullfile(d,'identification.json'),'w'); fprintf(fid,'%s',jsonencode(out)); fclose(fid);
distance_endpoints=[inf(D),sup(D)];
containment_endpoints=[inf(inclusion),sup(inclusion)];
save(fullfile(d,'identification_endpoints.mat'),'-v7','distance_endpoints','containment_endpoints','out');
assert(contained,'Cubic identification failed; see saved containment endpoints.');
