% Diagnostic endpoints for independent exact-rational/high-precision checks.
assert(~intvalinit('RoundingFailure'));
assert(~intvalinit('CheckRounding'));
assert(getround==0);
values = {
    'decimal', intval('0.1');
    'pi', intval('pi');
    'one_third', intval(1)/3;
    'sqrt_two', sqrt(intval(2));
    'tiny_product', intval(realmin)*intval(0.5);
    'real_power', intval('1.01')^80;
    'sin', sin(intval('pi')/6);
    'cos', cos(intval('pi')/3);
    'exp', exp(intval(1));
    'complex_product_real', real(intval(0.5+0.25i)*intval(0.125-0.25i));
    'complex_product_imag', imag(intval(0.5+0.25i)*intval(0.125-0.25i));
    'complex_reciprocal_real', real(1/intval(3+4i));
    'complex_reciprocal_imag', imag(1/intval(3+4i));
    'complex_exp_real', real(exp(1i*intval('pi')/3));
    'complex_exp_imag', imag(exp(1i*intval('pi')/3));
    'complex_abs', abs(intval(3+4i));
};
A = 0.1*ones(220);
B = intval(A)*intval(A);
values(end+1,:) = {'matrix_product',[min(inf(B(:))), max(sup(B(:)))]};
values(end+1,:) = {'real_norm',norm(intval(A),1)};
values(end+1,:) = {'real_sum',sum(intval(A(:,1)))};
Z = complex(A,2*A);
U = intval(Z)*intval(Z);
values(end+1,:) = {'complex_matrix_real',real(U(220,220))};
values(end+1,:) = {'complex_matrix_imag',imag(U(220,220))};
assert(getround==0 && ~intvalinit('RoundingFailure'));
for j = 1:size(values,1)
    v=values{j,2};
    if isa(v,'intval')
        endpoints = [inf(v),sup(v)];
    else
        endpoints = v;
    end
    fprintf('CAP_DIAGNOSTIC %s %s %s\n',values{j,1},num2hex(endpoints(1)),num2hex(endpoints(2)));
end
fprintf('CAP_ENVIRONMENT octave %s, %s\n',version,version('-blas'));
