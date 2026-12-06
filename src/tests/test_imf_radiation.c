// Analytic linear SSPs test the native table reader, uniform formation within a
// snapshot, delayed returns, passive-galaxy HMXBs and merger conservation.
#define _MAIN
#include "core/XRayHeatingFunctions.h"
#include "core/imf_radiation.h"
#include <hdf5_hl.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int failures;

static void check(const char* name, double got, double want)
{
  if (!isfinite(got) || fabs(got - want) > 1e-9 * fmax(fabs(want), 1e-99)) {
    fprintf(stderr, "%s: got %.14g, expected %.14g\n", name, got, want);
    failures++;
  }
}

static void check_lyman_normalization(void)
{
  strcpy(run_globals.params.TablesForXHeatingDir, IMF_HEATING_TABLE_DIR);
  spectral_emissivity(0, 1, 2);
  double photons = 0;
  for (int n = 2; n <= 23; n++) {
    double lo = (float)((4.0 / 3) * (1 - 1.0 / (n * n)));
    double hi = n == 23 ? 4.0 / 3 : (float)((4.0 / 3) * (1 - 1.0 / ((n + 1) * (n + 1))));
    const int steps = 256;
    for (int i = 0; i < steps; i++) {
      double nu = lo + (hi - lo) * (i + .5) / steps;
      photons += spectral_emissivity(nu, 0, 2) * NU_LA * (hi - lo) / steps;
    }
  }
  if (fabs(photons / run_globals.params.physics.ReionNionPhotPerBary - 1) > 1e-5) {
    fprintf(stderr, "Lyman spectrum integrated to %g photons per baryon\n", photons);
    failures++;
  }
}

static void write_fixture(const char* filename)
{
  hid_t h = H5Fcreate(filename, H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
  hsize_t dim = 2, shape[] = { 2, 2, 3 };
  double f[] = { 0, 1 }, z[] = { 0.001, 0.003 }, ages[] = { 0, 2, 4 };
  H5LTmake_dataset_double(h, "f_massive", 1, &dim, f);
  H5LTmake_dataset_double(h, "metallicity", 1, &dim, z);
  dim = 3;
  H5LTmake_dataset_double(h, "age_myr", 1, &dim, ages);
  const char* fields[] = {
    "Lnu1500", "Qion", "Qlyman", "LX", "returned_mass_fraction", "returned_metal_fraction", "sn_energy_erg_per_msun"
  };
  for (int field = 0; field < 7; field++) {
    double y[12];
    for (int i = 0; i < 2; i++)
      for (int j = 0; j < 2; j++)
        for (int a = 0; a < 3; a++) {
          double factor = 1 + i + j; // at the Z mid-point, the fixed IMF has a multiplier of 1.5
          double t = ages[a];
          double values[] = { 2e20, 1e46 * (4 - t), 2e46, 1e34 * fmax(0, t - 2), .05 * t, .005 * t, 1e48 * t };
          y[(2 * i + j) * 3 + a] = values[field] * factor;
        }
    H5LTmake_dataset_double(h, fields[field], 3, shape, y);
  }
  double lo = 200, hi = 2000;
  H5LTset_attribute_double(h, "/", "xray_min_ev", &lo, 1);
  H5LTset_attribute_double(h, "/", "xray_max_ev", &hi, 1);
  H5Fclose(h);
}

int main(int argc, char** argv)
{
  MPI_Init(&argc, &argv);
  run_globals.mpi_comm = MPI_COMM_WORLD;
  MPI_Comm_rank(MPI_COMM_WORLD, &run_globals.mpi_rank);
  MPI_Comm_size(MPI_COMM_WORLD, &run_globals.mpi_size);
  init_mlog(MPI_COMM_WORLD, stdout, stdout, stderr);
  char path[STRLEN] = "/tmp/meraxes-imf-radiation-XXXXXX";
  if (!run_globals.mpi_rank) {
    int fd = mkstemp(path);
    if (fd < 0)
      MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    close(fd);
    write_fixture(path);
  }
  MPI_Bcast(path, STRLEN, MPI_CHAR, 0, MPI_COMM_WORLD);
  run_params_t* p = &run_globals.params;
  strcpy(p->IMFRadiationTable, path);
  p->physics.Flag_IMF_transition = 2;
  p->physics.ReionNionPhotPerBary = 4000;
  p->physics.NuXrayThreshold = 500;
  p->physics.NuXraySoftCut = 2000;
  p->physics.SpecIndexXrayGal = 1;
  p->IMFXrayEfficiency = 2;
  p->Hubble_h = 1;
  p->BirthCloudLifetime = 1e6;
  run_globals.units.UnitMass_in_g = SOLAR_MASS;
  run_globals.units.UnitTime_in_Megayears = 1;
  run_globals.units.UnitTime_in_s = SEC_PER_MEGAYEAR;
  run_globals.units.UnitEnergy_in_cgs = 1e51;
  double times[] = { 10, 8, 6, 4, 2 }, redshifts[] = { 15, 14, 13, 12, 11 };
  run_globals.LTTime = times;
  run_globals.ZZ = redshifts;
  imf_radiation_init();
  check_lyman_normalization();
  galaxy_t g = { 0 }, satellite = { 0 };
  g.Fesc = .5;
  imf_radiation_record(&g, 1, 1, 1, .002);
  double r, m, birth, energy;
  imf_feedback_new(1, .002, 1, 1, &r, &m, &birth, &energy);
  check("current returned mass", r, .075);
  check("current gross metals", m, .0075);
  check("birth metals", birth, .075 * .002);
  check("current deposited energy in code units", energy, .0015);
  double total = r;
  imf_radiation_t light = imf_radiation_at(&g, 1);
  double converted = 1e46 * 1.5 * .5 * PROTONMASS / (4000 * SOLAR_MASS) * SEC_PER_MEGAYEAR;
  check("intrinsic UV", light.uv, 3e20);
  check("young UV", light.uv_young, 1.5e20);
  g.ColdGas = 1;
  g.DiskScaleLength = .001;
  p->DustTauUVISM = log(2.);
  p->DustTauUVBC = log(2.);
  check("two-component attenuated UV", imf_uv_dust(&g, 1, light), 1.125e20);
  check("prompt escaped ionizing rate", light.escaped_sfr, 3 * converted);
  check("prompt cumulative ionizing photons", light.escaped_mass, (4.0 - 2.0 / 3) * converted);
  check("delayed X-rays at birth", light.lx, 0);
  check("Lyman rate", light.lyman_sfr, 1.5 * 2e46 * PROTONMASS / (4000 * SOLAR_MASS) * SEC_PER_MEGAYEAR);
  imf_feedback_delayed(&g, 2, &r, &m, &birth, &energy);
  check("delayed returned mass", r, .15);
  total += r;
  light = imf_radiation_at(&g, 2);
  double escaping = 1.5e34 * 2 * log(4.) / log(10.);
  check("passive escaping delayed X-rays", light.lx, escaping);
  satellite.Fesc = .1;
  imf_radiation_record(&satellite, 1, 1, 2, .002);
  imf_radiation_merge(&g, &satellite);
  check("merger cache invalidation and luminosity conservation", imf_radiation_at(&g, 2).lx, 3 * escaping);
  check("merged satellite removed", imf_radiation_at(&satellite, 2).lx, 0);
  imf_feedback_delayed(&g, 3, &r, &m, &birth, &energy);
  check("final mixed cohort increment", r, 3 * .075);
  total += r / 3;
  check("integrated feedback equals asymptotic return", total, .3);
  check("UV after SSP endpoint", imf_radiation_at(&g, 4).uv, 0);
  check("asymptotic ion yield", imf_radiation_at(&g, 4).escaped_mass, 8 * converted * (.5 + 2 * .1) / .5);
  imf_feedback_delayed(&g, 4, &r, &m, &birth, &energy);
  check("feedback after SSP endpoint", r, 0);
  imf_feedback_cumulative(.5, .002, 2.5, &r, &m, &energy);
  check("trilinear return fraction", r, 2 * .05 * 2.5);
  imf_radiation_free(&g);
  imf_radiation_cleanup();
  MPI_Allreduce(MPI_IN_PLACE, &failures, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (!run_globals.mpi_rank)
    unlink(path);
  MPI_Finalize();
  return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
