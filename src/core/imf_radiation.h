#ifndef IMF_RADIATION_H
#define IMF_RADIATION_H
#include "meraxes.h"

typedef struct
{
  double uv;           // intrinsic rest-1500 A Lnu, erg/s/Hz
  double uv_young;     // part of uv produced by stars younger than the birth-cloud lifetime
  double lx;           // escaping soft X-ray band luminosity, erg/s
  double escaped_mass; // cumulative escaped ionizing photons in equivalent native stellar mass units
  double escaped_sfr;  // current escaped ionizing rate in equivalent native SFR units
  double lyman_sfr;    // 912--1216 A photon rate in equivalent native SFR units
} imf_radiation_t;

void imf_radiation_init(void);
void imf_radiation_cleanup(void);
void imf_radiation_free(galaxy_t* gal);
void imf_radiation_record(galaxy_t* gal, int birth_snap, int snapshot, double new_stars, double metallicity);
void imf_radiation_merge(galaxy_t* parent, galaxy_t* child);
imf_radiation_t imf_radiation_at(const galaxy_t* gal, int snapshot);
double imf_uv_dust(const galaxy_t* gal, int snapshot, imf_radiation_t light);
void imf_feedback_cumulative(double f,
                             double z_birth,
                             double age_myr,
                             double* returned,
                             double* metals,
                             double* energy);
double imf_feedback_last_age_myr(void);
// Responses per cohort in native mass and energy units (both carry 1/h).
void imf_feedback_new(double mass,
                      double z,
                      int birth_snap,
                      int eval_snap,
                      double* returned,
                      double* metals,
                      double* birth_metals,
                      double* energy);
void imf_feedback_delayed(const galaxy_t* gal,
                          int snapshot,
                          double* returned,
                          double* metals,
                          double* birth_metals,
                          double* energy);
#endif
