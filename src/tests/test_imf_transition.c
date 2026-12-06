#define _MAIN
#include "core/imf_transition.h"
#include <math.h>
#include <stdio.h>

static int check(int condition, const char* name)
{
  if (!condition)
    fprintf(stderr, "%s failed\n", name);
  return !condition;
}

int main(void)
{
  int failed = 0;
  galaxy_t gal = { 0 };
  double z[] = { 0, 10, 15, 30 };
  double time[] = { 12, 9, 6, 1 };
  run_globals.ZZ = z;
  run_globals.LTTime = time;
#if USE_MINI_HALOS
  gal.Galaxy_Population = 2;
#endif
  run_globals.params.physics.Flag_IMF_transition = 1;
  failed += check(fabs(imf_massive_fraction(1, 0.00134) - 0.4) < 1e-12, "Chon calibrated point");
  failed += check(fabs(imf_massive_fraction(3, 0.00134) - 0.8) < 1e-12, "redshift ceiling");
  failed += check(imf_massive_fraction(2, 0.0134) == 0, "solar limit");
  failed += check(imf_massive_fraction(2, 0) == imf_massive_fraction(2, 1.34e-6), "low Z limit");
  run_globals.params.physics.Flag_IMF_transition = 2;
  failed += check(imf_massive_fraction(2, 0) == 0, "fixed control");
  gal.LastIdentSnap = 0;
  gal.dt = 11;
  failed += check(imf_insitu_birth_snapshot(&gal, 3) == 1, "ghost birth");

  run_globals.params.physics.SfEfficiencyHighZSlope = 2;
  failed += check(imf_sfe_factor(&gal, 1) == 1.0, "SFE pivot");
  failed += check(fabs(imf_sfe_factor(&gal, 2) - pow(16.0 / 11.0, 2)) < 1e-12, "SFE slope");
  run_globals.params.physics.SfrBurstScatterDex = 0.3;
  double first = imf_sfe_factor(&gal, 1), mean = 0;
  failed += check(first == imf_sfe_factor(&gal, 1), "common random numbers");
  for (unsigned long id = 0; id < 50000; ++id) {
    gal.ID = id;
    mean += imf_sfe_factor(&gal, 1);
  }
  failed += check(fabs(mean / 50000 - 1) < 0.015, "lognormal normalization");
#if USE_MINI_HALOS
  gal.Galaxy_Population = 3;
  failed += check(imf_sfe_factor(&gal, 2) == 1, "Pop III native SFE");
#endif
  return failed != 0;
}
