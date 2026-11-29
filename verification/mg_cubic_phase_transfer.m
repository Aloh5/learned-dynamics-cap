% Identify the orbit of the unaligned cubic proof with the degree-five orbit.
% The aligned cubic certificate is already contained in the degree-five ball.
% Use the exact original cubic phase condition and its larger one-step ball.
base = getenv('MG_CUBIC_VERIFICATION_DIR');
dirs = {'cubic_1','cubic_3','cubic_aligned'};
c = cell(1,3); cert = cell(1,3);
for j=1:3
    c{j}=load(fullfile(base,dirs{j},'mg_fixed_parameter_candidate.mat'));
    data=load(fullfile(base,dirs{j},'mg_verification_endpoints.mat'));
    cert{j}=data.cert;
    assert(cert{j}.proof_success);
    assert(isequal(c{j}.phase,data.phase_row) && c{j}.phase_target==data.phase_target);
end
identified=jsondecode(fileread(fullfile(base,'cubic_aligned','identification.json')));
assert(identified.contained_in_theorem_ball && identified.identical_phase_row_and_target);
assert(c{1}.newton_steps==1 && c{2}.newton_steps==3);
assert(isequal(c{1}.phase,c{2}.phase) && c{1}.phase_target==c{2}.phase_target);
assert(c{1}.reference_omega==c{2}.reference_omega);
N=(numel(c{1}.u)-1)/2;
k=(-N:N).';
w=intval('1.01').^abs(k);
r1=intval(cert{1}.radius_decimal);
r3=intval(cert{2}.radius_decimal);
ra=intval(cert{3}.radius_decimal);
d31=abs(intval(c{2}.omega)-intval(c{1}.omega)) + ...
    sum(abs(intval(c{2}.u)-intval(c{1}.u)).*w);
contained3=d31+r3;
assert(sup(contained3)<inf(r1));

% Find a shift of the exact aligned periodic solution onto the unaligned
% cubic phase. A shift is an isometry in the weighted Fourier norm.
% The endpoints below bracket the negative of the numerical alignment.
mid=intval(getenv('MG_REVERSE_SHIFT_CENTER'));
width=intval('1e-7');
left=mid-width;
right=mid+width;
phase=intval(c{1}.phase);
target=intval(c{1}.phase_target);
dual=max(abs(phase(:))./w);
phase_error=dual*ra;
error_band=infsup(-sup(phase_error),sup(phase_error));
a=intval(c{3}.u);
phase_left=real(phase*(exp(1i*k*left).*a))-target+error_band;
phase_right=real(phase*(exp(1i*k*right).*a))-target+error_band;
assert((sup(phase_left)<0 && inf(phase_right)>0) || ...
    (sup(phase_right)<0 && inf(phase_left)>0),'No cubic phase crossing verified.');
shift=infsup(inf(left),sup(right));
shifted_center=exp(1i*k*shift).*a;
d_shifted=abs(intval(c{3}.omega)-intval(c{1}.omega)) ...
    +sum(abs(shifted_center-intval(c{1}.u)).*w);
contained_aligned=d_shifted+ra;
assert(sup(contained_aligned)<inf(r1),'Translated aligned solution misses the cubic ball.');
bounds=struct('shift',[inf(shift),sup(shift)], ...
    'phase_left',[inf(phase_left),sup(phase_left)],'phase_right',[inf(phase_right),sup(phase_right)], ...
    'first_ball_radius',[inf(r1),sup(r1)], ...
    'iteration3_contained_radius',[inf(contained3),sup(contained3)], ...
    'translated_aligned_contained_radius',[inf(contained_aligned),sup(contained_aligned)]);
out=struct('bounds',bounds,'phase_transfer_verified',true);
save(fullfile(base,'cubic_phase_transfer.mat'),'-v7','out');
fid=fopen(fullfile(base,'cubic_phase_transfer.json'),'w'); fprintf(fid,'%s\n',jsonencode(out)); fclose(fid);
disp(out)
