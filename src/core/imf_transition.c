#include "imf_transition.h"
#include <math.h>
#include <stdint.h>

bool imf_is_pop2(const galaxy_t* gal)
{
#if USE_MINI_HALOS
  return gal->Galaxy_Population == 2;
#else
  (void)gal;
  return true;
#endif
}

double imf_massive_fraction(int birth_snapshot, double metallicity)
{
  if (run_globals.params.physics.Flag_IMF_transition != 1)
    return 0.0;

  // Chon et al. (2022); Cueto et al. (2024), equations 10 and 11.
  // Hold the fit at the lowest simulated Z and highest simulated redshift.
  // Above 0.1 Zsun taper the top-heavy component to zero at solar abundance.
  double log_z = log10(fmax(1.e-4, metallicity / 0.0134));
  double redshift = fmin(20.0, fmax(0.0, run_globals.ZZ[birth_snapshot]));
  double x = 1.0 + fmin(-1.0, log_z);
  double f = 1.07 * (1.0 - pow(2.0, x)) + 0.04 * pow(2.67, x) * redshift;
  return fmax(0.0, fmin(1.0, f)) * fmax(0.0, fmin(1.0, -log_z));
}

static uint64_t mix_seed(uint64_t value)
{
  // SplitMix64 finalizer; the draw depends only on galaxy ID, snapshot and run seed.
  value = (value ^ (value >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
  value = (value ^ (value >> 27)) * UINT64_C(0x94d049bb133111eb);
  return value ^ (value >> 31);
}

double imf_sfe_factor(const galaxy_t* gal, int snapshot)
{
  const physics_params_t* p = &run_globals.params.physics;
  if (!imf_is_pop2(gal) || (p->SfEfficiencyHighZSlope == 0.0 && p->SfrBurstScatterDex == 0.0))
    return 1.0;
  double factor = pow(fmax(1.0, (1.0 + run_globals.ZZ[snapshot]) / 11.0), p->SfEfficiencyHighZSlope);
  if (p->SfrBurstScatterDex > 0.0) {
    uint64_t time_seed = ((uint64_t)(uint32_t)snapshot << 32) | (uint32_t)run_globals.params.RandomSeed;
    uint64_t key = mix_seed(time_seed) ^ (uint64_t)gal->ID;
    double u = ((mix_seed(key) >> 12) + 0.5) * 0x1p-52;
    double v = ((mix_seed(key + UINT64_C(0x9e3779b97f4a7c15)) >> 12) + 0.5) * 0x1p-52;
    double gaussian = sqrt(-2.0 * log(u)) * cos(2.0 * M_PI * v);
    double sigma = log(10.0) * p->SfrBurstScatterDex;
    factor *= exp(sigma * gaussian - 0.5 * sigma * sigma);
  }
  return factor;
}

int imf_insitu_birth_snapshot(const galaxy_t* gal, int snapshot)
{
  if (gal->LastIdentSnap >= 0 && gal->LastIdentSnap < snapshot - 1 && !run_globals.params.physics.Flag_IRA) {
    double birth_time = run_globals.LTTime[gal->LastIdentSnap] - 0.5 * gal->dt;
    for (int snap = snapshot - 1; snap >= gal->LastIdentSnap; --snap)
      if (run_globals.LTTime[snap] > birth_time)
        return snap;
  }
  return snapshot;
}
