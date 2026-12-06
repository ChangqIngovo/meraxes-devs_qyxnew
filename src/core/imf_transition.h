#ifndef IMF_TRANSITION_H
#define IMF_TRANSITION_H

#include "meraxes.h"

double imf_massive_fraction(int birth_snapshot, double metallicity);
double imf_sfe_factor(const galaxy_t* gal, int snapshot);
int imf_insitu_birth_snapshot(const galaxy_t* gal, int snapshot);
bool imf_is_pop2(const galaxy_t* gal);

#endif
