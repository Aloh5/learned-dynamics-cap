/* Build with gcc -shared -fPIC -O2 -frounding-math -ffp-contract=off -o fp_environment.so fp_environment.c -lm. */
#include <fenv.h>
#include <float.h>
#include <xmmintrin.h>

int cap_round_to_nearest(void)
{
    return fegetround() == FE_TONEAREST;
}

unsigned cap_mxcsr(void)
{
    return _mm_getcsr();
}

int cap_subnormal_arithmetic(void)
{
    volatile double minimum_normal = DBL_MIN;
    volatile double minimum_subnormal = DBL_TRUE_MIN;
    volatile double half = 0.5;
    volatile double two = 2.0;
    return minimum_normal * half == 0x0.8p-1022
        && minimum_subnormal * two == 0x0.0000000000002p-1022;
}
