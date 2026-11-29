% Interval enclosures of D_j = |omega_j - omega_0| + ||u_j - u_0||_nu, the
% distance from the step-j Newton iterate to the uncorrected candidate.
% All iterates share the phase condition of step 0.
%   MG_STEPS_DIR  folder with step_0, step_1, ... (default outputs_newton_steps)
%   MG_STEPS_MAX  last step (default 5)
% For the default folder the distance to the Theorem 6.2 center is added.
here = fileparts(mfilename('fullpath'));
steps_dir = getenv('MG_STEPS_DIR'); if isempty(steps_dir), steps_dir = 'outputs_newton_steps'; end
last = str2double(getenv('MG_STEPS_MAX')); if isnan(last), last = 5; end
base = fullfile(here,steps_dir);
orig = load(fullfile(base,'step_0','mg_fixed_parameter_candidate.mat'));
N = (length(orig.u)-1)/2; w = intval('1.01').^abs((-N:N)');
rows = struct('step',{},'D_lower',{},'D_upper',{},'radius',{},'radius_lower_root_upper',{},'Y_upper',{},'Z0_upper',{},'C_upper',{},'period_lower',{},'period_upper',{});
for j = 0:last
    d = fullfile(base,sprintf('step_%d',j));
    c = load(fullfile(d,'mg_fixed_parameter_candidate.mat'));
    cf = fullfile(d,'mg_fixed_parameter_certificate.json');
    if exist(cf,'file')
        cert = jsondecode(fileread(cf));
    else   % no proof at this step
        cert = struct('radius',NaN,'radius_lower_root_upper',NaN,'Y_upper',NaN,'Z0_upper',NaN,'C_upper',NaN, ...
                      'period_lower',NaN,'period_upper',NaN,'radius_decimal','none');
    end
    assert(isequal(orig.phase,c.phase) && orig.phase_target==c.phase_target);
    D = abs(intval(c.omega)-intval(orig.omega)) + sum(abs(intval(c.u)-intval(orig.u)).*w);
    rows(end+1) = struct('step',j,'D_lower',inf(D),'D_upper',sup(D),'radius',cert.radius,'radius_lower_root_upper',cert.radius_lower_root_upper, ...
        'Y_upper',cert.Y_upper,'Z0_upper',cert.Z0_upper,'C_upper',cert.C_upper,'period_lower',cert.period_lower,'period_upper',cert.period_upper);
    fprintf('step %d: D in [%.15e, %.15e], radius %s\n', j, inf(D), sup(D), cert.radius_decimal);
end
out = struct('steps',rows);
if strcmp(steps_dir,'outputs_newton_steps')
    refined = load(fullfile(here,'outputs_newton_refined','mg_fixed_parameter_candidate.mat'));
    assert(isequal(orig.u,refined.initial_u) && isequal(orig.phase,refined.phase));
    Dref = abs(intval(refined.omega)-intval(orig.omega)) + sum(abs(intval(refined.u)-intval(orig.u)).*w);
    fprintf('Theorem 6.2 center: D in [%.15e, %.15e]\n', inf(Dref), sup(Dref));
    out.refined_center_D_lower = inf(Dref); out.refined_center_D_upper = sup(Dref);
end
fid = fopen(fullfile(base,'center_distances.json'),'w'); fprintf(fid,'%s',jsonencode(out,PrettyPrint=true)); fclose(fid);
