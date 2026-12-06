#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "imf_radiation.h"
#include "imf_transition.h"
#include "misc_tools.h"

enum
{
  UV,
  ION,
  LYMAN,
  XRAY,
  RETURNED,
  METALS,
  ENERGY,
  N_RESPONSE
};
static const char* const dataset[N_RESPONSE] = {
  "Lnu1500", "Qion", "Qlyman", "LX", "returned_mass_fraction", "returned_metal_fraction", "sn_energy_erg_per_msun"
};
static double *fraction, *metallicity, *age;
static int nf, nz, na;
static double* response[N_RESPONSE];
static double* integral[N_RESPONSE]; // time in Myr, convert to seconds when accumulating photon counts
static double* ion_second_integral;
static double last_feedback_age, xray_scale;

typedef struct
{
  int snapshot;
  double mass, z, f, fesc;
} cohort_t;

struct imf_radiation_history
{
  size_t count, capacity;
  int cached_snapshot;
  imf_radiation_t cached;
  cohort_t cohorts[];
};

static void fail(const char* message)
{
  mlog_error("IMF stellar population table %s: %s", run_globals.params.IMFRadiationTable, message);
  ABORT(EXIT_FAILURE);
}

static double* array(size_t count)
{
  double* result = calloc(count, sizeof(*result));
  if (!result)
    fail("out of memory");
  return result;
}

static hid_t open_dataset(hid_t file, const char* name, int rank, hsize_t* dims)
{
  hid_t ds = H5Dopen2(file, name, H5P_DEFAULT);
  if (ds < 0)
    fail(name);
  hid_t space = H5Dget_space(ds);
  if (space < 0 || H5Sget_simple_extent_ndims(space) != rank || H5Sget_simple_extent_dims(space, dims, NULL) < 0)
    fail(name);
  H5Sclose(space);
  return ds;
}

static double* read_axis(hid_t file, const char* name, int* n)
{
  double* values;
  if (run_globals.mpi_rank == 0) {
    hsize_t len;
    hid_t ds = open_dataset(file, name, 1, &len);
    if (len < 2 || len > INT_MAX)
      fail(name);
    *n = (int)len;
    values = array(len);
    if (H5Dread(ds, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, values) < 0)
      fail(name);
    H5Dclose(ds);
    for (int i = 0; i < *n; i++)
      if (!isfinite(values[i]) || values[i] < 0 || (i && values[i] <= values[i - 1]))
        fail(name);
  } else {
    values = NULL;
  }
  MPI_Bcast(n, 1, MPI_INT, 0, run_globals.mpi_comm);
  if (!values)
    values = array(*n);
  MPI_Bcast(values, *n, MPI_DOUBLE, 0, run_globals.mpi_comm);
  return values;
}

static double band_edge(hid_t file, const char* name)
{
  hid_t attr = H5Aopen(file, name, H5P_DEFAULT);
  if (attr < 0)
    fail(name);
  hid_t space = H5Aget_space(attr);
  double value;
  if (space < 0 || H5Sget_simple_extent_npoints(space) != 1 || H5Aread(attr, H5T_NATIVE_DOUBLE, &value) < 0)
    fail(name);
  H5Sclose(space);
  H5Aclose(attr);
  return value;
}

static double energy_integral(double lo, double hi, double exponent)
{
  if (fabs(exponent) < 1e-12)
    return log(hi / lo);
  return pow(lo, exponent) * expm1(exponent * log(hi / lo)) / exponent;
}

void imf_radiation_init(void)
{
  const run_params_t* p = &run_globals.params;
  if (!p->physics.Flag_IMF_transition)
    return;
  if (p->physics.Flag_UseXrayMetallicity || p->physics.XrayScatterDex != 0 || p->physics.Flag_RemoveSFRScatter ||
      p->physics.EscapeFracScatterDex != 0)
    fail("cohort emissivities require the legacy SFR-remapping and source-residual options to be disabled");
  if (!isfinite(p->physics.ReionNionPhotPerBary) || !(p->physics.ReionNionPhotPerBary > 0) ||
      !isfinite(p->IMFXrayEfficiency) || p->IMFXrayEfficiency < 0)
    fail("invalid ReionNionPhotPerBary or IMFXrayEfficiency");
  hid_t file = -1;
  if (run_globals.mpi_rank == 0) {
    file = H5Fopen(p->IMFRadiationTable, H5F_ACC_RDONLY, H5P_DEFAULT);
    if (file < 0)
      fail("cannot open file");
    double lo = band_edge(file, "xray_min_ev"), hi = band_edge(file, "xray_max_ev");
    double cut = p->physics.NuXrayThreshold;
    if (!(lo > 0 && cut >= lo && cut < hi && hi == p->physics.NuXraySoftCut))
      fail("require xray_min_ev <= NuXrayThreshold < xray_max_ev = NuXraySoftCut");
    double exponent = 1.0 - p->physics.SpecIndexXrayGal;
    xray_scale = p->IMFXrayEfficiency * energy_integral(cut, hi, exponent) / energy_integral(lo, hi, exponent);
    if (!isfinite(xray_scale))
      fail("invalid soft X-ray spectrum parameters");
  }
  MPI_Bcast(&xray_scale, 1, MPI_DOUBLE, 0, run_globals.mpi_comm);
  fraction = read_axis(file, "f_massive", &nf);
  metallicity = read_axis(file, "metallicity", &nz);
  age = read_axis(file, "age_myr", &na);
  if (fraction[0] != 0 || fraction[nf - 1] != 1 || age[0] != 0 || nf > INT_MAX / nz / na)
    fail("invalid axis limits or dimensions");
  int count = nf * nz * na;
  ion_second_integral = array(count);
  last_feedback_age = 0;
  for (int field = 0; field < N_RESPONSE; field++) {
    double* y = response[field] = array(count);
    if (run_globals.mpi_rank == 0) {
      hsize_t dims[3];
      hid_t ds = open_dataset(file, dataset[field], 3, dims);
      if (dims[0] != (hsize_t)nf || dims[1] != (hsize_t)nz || dims[2] != (hsize_t)na ||
          H5Dread(ds, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, y) < 0)
        fail(dataset[field]);
      H5Dclose(ds);
    }
    MPI_Bcast(y, count, MPI_DOUBLE, 0, run_globals.mpi_comm);
    integral[field] = array(count);
    for (int i = 0; i < count; i++) {
      int a = i % na;
      if (!isfinite(y[i]) || y[i] < 0)
        fail(dataset[field]);
      if (field >= RETURNED) {
        if ((!a && y[i] != 0) || (a && y[i] < y[i - 1]) || (field == RETURNED && y[i] > 1) ||
            (field == METALS && y[i] > response[RETURNED][i]))
          fail(dataset[field]);
        if (a && y[i] > y[i - 1])
          last_feedback_age = fmax(last_feedback_age, age[a]);
      }
      if (a) {
        double dt = age[a] - age[a - 1];
        double* sum = integral[field];
        sum[i] = sum[i - 1] + dt * (y[i - 1] + y[i]) / 2;
        if (field == ION)
          ion_second_integral[i] = ion_second_integral[i - 1] + dt * (sum[i - 1] + dt * (2 * y[i - 1] + y[i]) / 6);
      }
    }
  }
  if (run_globals.mpi_rank == 0)
    H5Fclose(file);
}

void imf_radiation_cleanup(void)
{
  free(age);
  age = NULL;
  free(fraction);
  fraction = NULL;
  free(metallicity);
  metallicity = NULL;
  free(ion_second_integral);
  ion_second_integral = NULL;
  for (int i = 0; i < N_RESPONSE; i++) {
    free(response[i]);
    response[i] = NULL;
    free(integral[i]);
    integral[i] = NULL;
  }
}

typedef struct
{
  int index;
  double weight;
} bracket_t;

static bracket_t bracket(const double* axis, int n, double x)
{
  if (x <= axis[0])
    return (bracket_t){ 0, 0 };
  if (x >= axis[n - 1])
    return (bracket_t){ n - 2, 1 };
  int lo = 0, hi = n - 1;
  while (hi - lo > 1) {
    int mid = lo + (hi - lo) / 2;
    if (axis[mid] <= x)
      lo = mid;
    else
      hi = mid;
  }
  return (bracket_t){ lo, (x - axis[lo]) / (axis[hi] - axis[lo]) };
}

double imf_feedback_last_age_myr(void)
{
  return last_feedback_age;
}

void imf_feedback_cumulative(double f, double z, double t, double* returned, double* metals, double* energy)
{
  bracket_t F = bracket(fraction, nf, f), Z = bracket(metallicity, nz, z), T = bracket(age, na, t);
  double result[3] = { 0 };
  for (int i = 0; i < 2; i++)
    for (int j = 0; j < 2; j++) {
      int cell = ((F.index + i) * nz + Z.index + j) * na + T.index;
      double w = (i ? F.weight : 1 - F.weight) * (j ? Z.weight : 1 - Z.weight);
      for (int k = RETURNED; k <= ENERGY; k++) {
        double* y = response[k] + cell;
        result[k - RETURNED] += w * (y[0] + T.weight * (y[1] - y[0]));
      }
    }
  *returned = result[0];
  *metals = result[1];
  *energy = result[2];
}

// Continuous, uniform formation within each birth interval. Integrating each linear SSP segment
// prevents a long snapshot from skipping the short UV-bright phase or the onset of HMXBs.
typedef struct
{
  int i;
  double t, d, u;
} age_point_t;
static age_point_t age_point(double t)
{
  bracket_t b = bracket(age, na, t);
  return (age_point_t){ b.index, t, fmin(t, age[na - 1]) - age[b.index], b.weight };
}

static double rate(int field, int offset, age_point_t a)
{
  if (a.t > age[na - 1])
    return 0;
  const double* y = response[field] + offset + a.i;
  return y[0] + a.u * (y[1] - y[0]);
}

static double primitive(int field, int offset, age_point_t a)
{
  if (a.t >= age[na - 1])
    return integral[field][offset + na - 1];
  int i = offset + a.i;
  return integral[field][i] + 0.5 * a.d * (response[field][i] + rate(field, offset, a));
}

static double second_ion(int offset, age_point_t a)
{
  if (a.t >= age[na - 1]) {
    int i = offset + na - 1;
    return ion_second_integral[i] + (a.t - age[na - 1]) * integral[ION][i];
  }
  int i = offset + a.i;
  return ion_second_integral[i] + a.d * (integral[ION][i] + a.d * (2 * response[ION][i] + rate(ION, offset, a)) / 6);
}

static double mean_rate(int field, int offset, age_point_t lo, age_point_t hi)
{
  if (hi.t == lo.t)
    return rate(field, offset, lo);
  return (primitive(field, offset, hi) - primitive(field, offset, lo)) / (hi.t - lo.t);
}

// Cumulative feedback kernels saturate after the final SN, including ages beyond
// the table. Compare the same interval-averaged SSP at successive output times.
static double feedback_fraction(int field, int offset, age_point_t lo, age_point_t hi)
{
  if (lo.t >= last_feedback_age)
    return response[field][offset + na - 1];
  if (hi.t == lo.t)
    return rate(field, offset, lo);
  double beyond = fmax(0, hi.t - age[na - 1]);
  return (primitive(field, offset, hi) - primitive(field, offset, lo) + beyond * response[field][offset + na - 1]) /
         (hi.t - lo.t);
}

static void cohort_feedback(cohort_t c,
                            int snap,
                            int difference,
                            double* returned,
                            double* metals,
                            double* birth_metals,
                            double* energy)
{
  double to_myr = run_globals.units.UnitTime_in_Megayears / run_globals.params.Hubble_h;
  double end = run_globals.LTTime[snap];
  double dt = (difference && snap > 0) ? (run_globals.LTTime[snap - 1] - end) * to_myr : 0;
  double lo_t = (run_globals.LTTime[c.snapshot] - end) * to_myr;
  if (difference && lo_t - dt >= last_feedback_age)
    return;
  int start = c.snapshot > 0 ? c.snapshot - 1 : 0;
  double hi_t = (run_globals.LTTime[start] - end) * to_myr;
  age_point_t lo = age_point(lo_t), hi = age_point(hi_t);
  age_point_t lo_prev = age_point(fmax(0, lo_t - dt)), hi_prev = age_point(fmax(0, hi_t - dt));
  bracket_t F = bracket(fraction, nf, c.f), Z = bracket(metallicity, nz, c.z);
  double sum[3] = { 0 };
  for (int i = 0; i < 2; i++)
    for (int j = 0; j < 2; j++) {
      double w = (i ? F.weight : 1 - F.weight) * (j ? Z.weight : 1 - Z.weight) * c.mass;
      if (w == 0)
        continue;
      int o = ((F.index + i) * nz + Z.index + j) * na;
      for (int q = RETURNED; q <= ENERGY; q++) {
        double net = feedback_fraction(q, o, lo, hi);
        if (difference)
          net -= feedback_fraction(q, o, lo_prev, hi_prev);
        sum[q - RETURNED] += w * fmax(0, net);
      }
    }
  *returned += sum[0];
  *metals += sum[1];
  *birth_metals += sum[0] * c.z;
  *energy += sum[2] * (run_globals.units.UnitMass_in_g / SOLAR_MASS) / run_globals.units.UnitEnergy_in_cgs;
}

void imf_feedback_new(double mass,
                      double z,
                      int birth_snap,
                      int eval_snap,
                      double* returned,
                      double* metals,
                      double* birth_metals,
                      double* energy)
{
  *returned = *metals = *birth_metals = *energy = 0;
  cohort_t c = { birth_snap, mass, z, imf_massive_fraction(birth_snap, z), 0 };
  cohort_feedback(c, eval_snap, 0, returned, metals, birth_metals, energy);
}

void imf_feedback_delayed(const galaxy_t* gal,
                          int snapshot,
                          double* returned,
                          double* metals,
                          double* birth_metals,
                          double* energy)
{
  *returned = *metals = *birth_metals = *energy = 0;
  struct imf_radiation_history* h = gal->imf_history;
  if (!h)
    return;
  for (size_t i = 0; i < h->count; i++)
    if (h->cohorts[i].snapshot < snapshot)
      cohort_feedback(h->cohorts[i], snapshot, 1, returned, metals, birth_metals, energy);
}

static struct imf_radiation_history* reserve(galaxy_t* gal, size_t extra)
{
  struct imf_radiation_history* h = gal->imf_history;
  size_t used = h ? h->count : 0;
  if (!h || h->capacity - used < extra) {
    if (extra > SIZE_MAX - used || used + extra > (SIZE_MAX - sizeof(*h)) / (2 * sizeof(cohort_t)))
      fail("cohort history too large");
    size_t capacity = 2 * (used + extra);
    h = realloc(h, sizeof(*h) + capacity * sizeof(cohort_t));
    if (!h)
      fail("cannot allocate galaxy cohort history");
    h->capacity = capacity;
    h->count = used;
    gal->imf_history = h;
  }
  h->cached_snapshot = -1;
  return h;
}

void imf_radiation_record(galaxy_t* gal, int birth_snap, int snapshot, double new_stars, double z)
{
  if (!run_globals.params.physics.Flag_IMF_transition || new_stars == 0)
    return;
  if (!(new_stars > 0) || !isfinite(new_stars) || !isfinite(z) || z < 0 || birth_snap < 0 || birth_snap > snapshot ||
      !isfinite(gal->Fesc))
    fail("invalid stellar birth event");
  struct imf_radiation_history* h = reserve(gal, 1);
  h->cohorts[h->count++] = (cohort_t){ birth_snap, new_stars, z, imf_massive_fraction(birth_snap, z), gal->Fesc };
}

void imf_radiation_free(galaxy_t* gal)
{
  free(gal->imf_history);
  gal->imf_history = NULL;
}

void imf_radiation_merge(galaxy_t* parent, galaxy_t* child)
{
  struct imf_radiation_history* h = child->imf_history;
  if (!h)
    return;
  if (!parent->imf_history) {
    parent->imf_history = h;
    child->imf_history = NULL;
    h->cached_snapshot = -1;
    return;
  }
  struct imf_radiation_history* dest = reserve(parent, h->count);
  memcpy(dest->cohorts + dest->count, h->cohorts, h->count * sizeof(cohort_t));
  dest->count += h->count;
  imf_radiation_free(child);
}

imf_radiation_t imf_radiation_at(const galaxy_t* gal, int snapshot)
{
  imf_radiation_t v = { 0 };
  struct imf_radiation_history* h = gal->imf_history;
  if (!h)
    return v;
  if (h->cached_snapshot == snapshot)
    return h->cached;
  double time_unit = run_globals.units.UnitTime_in_Megayears / run_globals.params.Hubble_h;
  double mass_unit = run_globals.units.UnitMass_in_g / (SOLAR_MASS * run_globals.params.Hubble_h);
  double t_bc = run_globals.params.BirthCloudLifetime / 1e6;
  for (size_t k = 0; k < h->count; k++) {
    cohort_t c = h->cohorts[k];
    if (c.snapshot > snapshot)
      continue;
    int start = c.snapshot > 0 ? c.snapshot - 1 : 0;
    double end_time = run_globals.LTTime[snapshot];
    age_point_t lo = age_point((run_globals.LTTime[c.snapshot] - end_time) * time_unit);
    age_point_t hi = age_point((run_globals.LTTime[start] - end_time) * time_unit);
    age_point_t bc = age_point(fmin(hi.t, t_bc));
    bracket_t F = bracket(fraction, nf, c.f), Z = bracket(metallicity, nz, c.z);
    for (int i = 0; i < 2; i++)
      for (int j = 0; j < 2; j++) {
        double w = (i ? F.weight : 1 - F.weight) * (j ? Z.weight : 1 - Z.weight) * c.mass * mass_unit;
        if (w == 0)
          continue;
        int o = ((F.index + i) * nz + Z.index + j) * na;
        double uv = w * mean_rate(UV, o, lo, hi);
        v.uv += uv;
        if (hi.t < t_bc)
          v.uv_young += uv;
        else if (lo.t < t_bc)
          v.uv_young += w * (primitive(UV, o, bc) - primitive(UV, o, lo)) / (hi.t - lo.t);
        v.lx += w * mean_rate(XRAY, o, lo, hi);
        v.lyman_sfr += w * mean_rate(LYMAN, o, lo, hi);
        v.escaped_sfr += w * c.fesc * mean_rate(ION, o, lo, hi);
        double emitted;
        if (lo.t >= age[na - 1] || hi.t == lo.t)
          emitted = primitive(ION, o, lo);
        else
          emitted = (second_ion(o, hi) - second_ion(o, lo)) / (hi.t - lo.t);
        v.escaped_mass += w * c.fesc * emitted;
      }
  }
  double yield_conversion =
    PROTONMASS / (run_globals.params.physics.ReionNionPhotPerBary * run_globals.units.UnitMass_in_g);
  v.escaped_mass *= yield_conversion * SEC_PER_MEGAYEAR * run_globals.params.Hubble_h;
  v.escaped_sfr *= yield_conversion * run_globals.units.UnitTime_in_s;
  v.lyman_sfr *= yield_conversion * run_globals.units.UnitTime_in_s;
  v.lx *= xray_scale;
  h->cached = v;
  h->cached_snapshot = snapshot;
  return v;
}

double imf_uv_dust(const galaxy_t* gal, int snapshot, imf_radiation_t light)
{
  if (light.uv == 0 || gal->ColdGas <= 0 || gal->DiskScaleLength <= 0)
    return light.uv;
  const run_params_t* p = &run_globals.params;
  // Qiu et al. (2019), equations 14 and 18--20, evaluated at 1500 A.
  double factor = pow(calc_metallicity(gal->ColdGas, gal->MetalsColdGas) / 0.02, p->DustMetallicityScale) *
                  gal->ColdGas / pow(gal->DiskScaleLength * 1e3, 2) * exp(p->DustAZ * run_globals.ZZ[snapshot]);
  double tau_ism = p->DustTauUVISM * factor * pow(1500.0 / 1600.0, p->DustNISM);
  double tau_bc = p->DustTauUVBC * factor * pow(1500.0 / 1600.0, p->DustNBC);
  return exp(-tau_ism) * (fmax(0, light.uv - light.uv_young) + exp(-tau_bc) * light.uv_young);
}
