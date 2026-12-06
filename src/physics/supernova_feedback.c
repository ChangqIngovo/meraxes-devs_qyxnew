#include <assert.h>
#include <math.h>

#include "core/imf_radiation.h"
#include "core/imf_transition.h"
#include "core/misc_tools.h"
#include "core/stellar_feedback.h"
#if USE_MINI_HALOS
#include "core/PopIII.h"
#include "core/virial_properties.h"
#endif
#include "meraxes.h"
#include "supernova_feedback.h"

static void update_sn_reservoirs(galaxy_t* gal,
                                 double m_reheat,
                                 double m_eject,
                                 double m_recycled,
                                 double m_recycled_III,
                                 double m_recycled_II,
                                 double m_remnant,
                                 double new_metals,
                                 double stellar_metal_loss)
{
  double metallicity;
  double retained_fraction;
  double transferred_fraction;
  galaxy_t* central;

  // If this is a ghost then it doesn't have an identified halo at this
  // snapshot.  We will therefore dump all of the reheated gas into the ghost's
  // hot halo, to be recollected and distributed when the ghost is reidentified
  // at a later time.
  if (gal->ghost_flag)
    central = gal;
  else
    central = gal->Halo->FOFGroup->FirstOccupiedHalo->Galaxy;

  gal->StellarMass -= m_recycled;
#if USE_MINI_HALOS
  gal->StellarMass -= m_remnant;
  gal->StellarMass_II -= m_recycled_II;
  gal->StellarMass_III -= (m_recycled_III + m_remnant);
  gal->Remnant_Mass += m_remnant;
#endif
  // SSP gross ejecta include newly synthesized elements. Only the birth
  // metals carried by the returned material leave the stellar reservoir.
  gal->MetalsStellarMass -= stellar_metal_loss;
  gal->ColdGas += m_recycled;

  // assuming instantaneous recycling approximation and enrichment from SNII
  // only, work out the mass of metals returned to the ISM by this SF burst
  if (gal->ColdGas > 1e-10)
    gal->MetalsColdGas += new_metals;
  else
    central->MetalsHotGas += new_metals;

  // make sure we aren't trying to use more cold gas than is available...
  if (m_reheat > gal->ColdGas)
    m_reheat = gal->ColdGas;

  retained_fraction = run_globals.params.physics.SnMetalRetentionFraction;
  transferred_fraction = 1.0 - retained_fraction;
  metallicity = calc_metallicity(gal->ColdGas, gal->MetalsColdGas);

  gal->ColdGas -= m_reheat;
  gal->MetalsColdGas -= m_reheat * metallicity * transferred_fraction;
  central->MetalsHotGas += m_reheat * metallicity * transferred_fraction;
  central->HotGas += m_reheat;

  // With metal retention, heavy reheating can leave more metals than cold gas
  // to hold them (all of them if every bit is reheated); move the excess to the
  // hot phase so metal mass is conserved and metallicity stays physical.
  if (retained_fraction > 0.0 && gal->MetalsColdGas > gal->ColdGas) {
    central->MetalsHotGas += gal->MetalsColdGas - gal->ColdGas;
    gal->MetalsColdGas = gal->ColdGas;
  }

  // If this is a ghost then we don't know what the real ejected mass is as we
  // don't know the properties of the halo!
  if (!gal->ghost_flag) {
    metallicity = calc_metallicity(central->HotGas, central->MetalsHotGas);

    if (m_eject > central->HotGas)
      m_eject = central->HotGas;

    central->HotGas -= m_eject;
    central->MetalsHotGas -= m_eject * metallicity;
    central->EjectedGas += m_eject;
    central->MetalsEjectedGas += m_eject * metallicity;
  }

  // Check the validity of the modified reservoir values
  CLAMP_NEGATIVE(central->HotGas);
  CLAMP_NEGATIVE(central->MetalsHotGas);
  CLAMP_NEGATIVE(gal->ColdGas);
  CLAMP_NEGATIVE(gal->MetalsColdGas);
  CLAMP_NEGATIVE(gal->StellarMass);
#if USE_MINI_HALOS
  CLAMP_NEGATIVE(gal->StellarMass_II);
  CLAMP_NEGATIVE(gal->StellarMass_III);
  CLAMP_NEGATIVE(gal->Remnant_Mass);
#endif
  CLAMP_NEGATIVE(gal->MetalsStellarMass);
  CLAMP_NEGATIVE(central->EjectedGas);
  CLAMP_NEGATIVE(central->MetalsEjectedGas);
}

void update_reservoirs_from_sn_feedback(galaxy_t* gal,
                                        double m_reheat,
                                        double m_eject,
                                        double m_recycled,
                                        double m_recycled_III,
                                        double m_recycled_II,
                                        double m_remnant,
                                        double new_metals)
{
  update_sn_reservoirs(
    gal, m_reheat, m_eject, m_recycled, m_recycled_III, m_recycled_II, m_remnant, new_metals, new_metals);
}

static double imf_reference_energy(void)
{
  // Both arms share the total CCSN energy of one fixed-IMF Salpeter population.
  double returned, metals, energy;
  imf_feedback_cumulative(0.0, 0.0134, imf_feedback_last_age_myr(), &returned, &metals, &energy);
  if (!(energy > 0.0)) {
    mlog_error("Zero reference Salpeter supernova energy in IMFRadiationTable.");
    ABORT(EXIT_FAILURE);
  }
  return energy * (run_globals.units.UnitMass_in_g / SOLAR_MASS) / run_globals.units.UnitEnergy_in_cgs;
}

static inline double calc_ejected_mass(double* m_reheat, double sn_energy, double Vvir, double fof_Vvir)
{
  double m_eject = 0.0;

  if (*m_reheat > 0) {
    if (run_globals.params.physics.Flag_ReheatToFOFGroupTemp)
      Vvir = fof_Vvir;

    // Begin by calculating if we have enough energy to get m_reheat of gas to
    // Tvir of the host *subhalo*.
    double Vvir_sqrd = Vvir * Vvir;
    double reheated_energy = 0.5 * (*m_reheat) * Vvir_sqrd;
    double specific_hot_halo_energy = 0.5 * Vvir_sqrd;

    m_eject = (sn_energy - reheated_energy) / specific_hot_halo_energy;

    if (m_eject <= 0) {
      // If there is not enough energy to reheat all of the gas to Tvir of the
      // subhalo then how much can we reheat?
      m_eject = 0.0;
      *m_reheat = 2.0 * sn_energy / Vvir_sqrd;
    } else if (fof_Vvir > 0) {
      // If we were able to reheat all of the mass with energy left to spare,
      // is there enough energy to further eject gas from the host *FOF group*?
      Vvir_sqrd = fof_Vvir * fof_Vvir;
      reheated_energy = 0.5 * (*m_reheat) * Vvir_sqrd;
      specific_hot_halo_energy = 0.5 * Vvir_sqrd;

      m_eject = (sn_energy - reheated_energy) / specific_hot_halo_energy;

      CLAMP_NEGATIVE(m_eject);
    }
  }

  return m_eject;
}

static inline double calc_sn_reheat_eff(galaxy_t* gal, int snapshot, int flag_population)
{
  double Vmax = gal->Vmax; // Vmax is in a unit of km/s
  double zplus1 = 1. + run_globals.ZZ[snapshot];
  physics_params_t* params = &run_globals.params.physics;
  int SnModel = params->SnModel;
  double SnReheatRedshiftDep;
  double SnReheatEff;
  double SnReheatScaling;
  double SnReheatNorm;
  double SnReheatLimit;
#if USE_MINI_HALOS
  if (flag_population == 2) {
#endif
    SnReheatRedshiftDep = params->SnReheatRedshiftDep;
    SnReheatEff = params->SnReheatEff;
    SnReheatScaling = params->SnReheatScaling;
    SnReheatNorm = params->SnReheatNorm;
    SnReheatLimit = params->SnReheatLimit;
#if USE_MINI_HALOS
  } else if (flag_population == 3) {
    SnReheatRedshiftDep = params->SnReheatRedshiftDep_III;
    SnReheatEff = params->SnReheatEff_III;
    SnReheatScaling = params->SnReheatScaling_III;
    SnReheatNorm = params->SnReheatNorm_III;
    SnReheatLimit = params->SnReheatLimit_III;
  }
#endif
  switch (SnModel) {
    case 1: // Guo et al. 2011 with redshift dependence
      SnReheatEff *= pow(zplus1 / 4., SnReheatRedshiftDep) * (.5 + pow(Vmax / SnReheatNorm, -SnReheatScaling));
      break;
    case 2: // Muratov et al. 2015
      if (Vmax < SnReheatNorm)
        SnReheatScaling = params->SnReheatScaling2;
      SnReheatEff *= pow(zplus1 / 4., SnReheatRedshiftDep) * pow(Vmax / SnReheatNorm, -SnReheatScaling);
      break;
    default:
      mlog_error("Unknonw SnModel!");
      ABORT(EXIT_FAILURE);
      break;
  }
  if (SnReheatEff < SnReheatLimit)
    return SnReheatEff;
  else
    return SnReheatLimit;
}

static inline double calc_sn_ejection_eff(galaxy_t* gal, int snapshot, int flag_population)
{
  double Vmax = gal->Vmax; // Vmax is in a unit of km/s
  double zplus1 = 1. + run_globals.ZZ[snapshot];
  physics_params_t* params = &run_globals.params.physics;
  int SnModel = params->SnModel;
  double SnEjectionRedshiftDep;
  double SnEjectionEff;
  double SnEjectionScaling;
  double SnEjectionNorm;
#if USE_MINI_HALOS
  if (flag_population == 2) {
#endif
    SnEjectionRedshiftDep = params->SnEjectionRedshiftDep;
    SnEjectionEff = params->SnEjectionEff;
    SnEjectionScaling = params->SnEjectionScaling;
    SnEjectionNorm = params->SnEjectionNorm;
#if USE_MINI_HALOS
  } else if (flag_population == 3) {
    SnEjectionRedshiftDep = params->SnEjectionRedshiftDep_III;
    SnEjectionEff = params->SnEjectionEff_III;
    SnEjectionScaling = params->SnEjectionScaling_III;
    SnEjectionNorm = params->SnEjectionNorm_III;
  }
#endif
  switch (SnModel) {
    case 1: // Guo et al. 2011 with redshift dependence
      SnEjectionEff *= pow(zplus1 / 4., SnEjectionRedshiftDep) * (.5 + pow(Vmax / SnEjectionNorm, -SnEjectionScaling));
      break;
    case 2:
      // Use the same value with that is used for the mass loading
      if (Vmax < SnEjectionNorm)
        SnEjectionScaling = params->SnEjectionScaling2;
      SnEjectionEff *= pow(zplus1 / 4., SnEjectionRedshiftDep) * pow(Vmax / SnEjectionNorm, -SnEjectionScaling);
      break;
    default:
      mlog_error("Unknonw SnModel!");
      ABORT(EXIT_FAILURE);
      break;
  }
  if (SnEjectionEff < 1.)
    return SnEjectionEff;
  else
    return 1.;
}

void delayed_supernova_feedback(galaxy_t* gal, int snapshot)
{
  double sn_energy = 0.0;
  double m_reheat = 0.0;
  double m_eject = 0.0;
  double m_recycled = 0.0;
  double new_metals = 0.0;
  double fof_Vvir;

  double sn_energy_II = 0.0;
  double sn_energy_III = 0.0;
  double m_reheat_II = 0.0;
  double m_reheat_III = 0.0;
  double m_recycled_II = 0.0;
  double m_recycled_III = 0.0;
  double m_stars_II = 0.0;
  double m_stars_III = 0.0;
  double m_remnant = 0.0;

#if USE_MINI_HALOS
  double NumberSNII = run_globals.NumberSNII;
  double MassSNII = run_globals.MassSNII;
  double MassBHs = run_globals.MassBHs;

  double energy_unit = run_globals.units.UnitEnergy_in_cgs;
#endif
  bool cohort_feedback = run_globals.params.physics.Flag_IMF_transition != 0;
  double birth_metals = 0.0;
  double pop2_gross_metals = 0.0;
  if (cohort_feedback) {
    imf_feedback_delayed(gal, snapshot, &m_recycled_II, &pop2_gross_metals, &birth_metals, &sn_energy_II);
    new_metals = pop2_gross_metals;
  }

  // If we are at snapshot < N_HISTORY_SNAPS-1 then only try to look back to snapshot 0
  int n_bursts = (snapshot >= N_HISTORY_SNAPS) ? N_HISTORY_SNAPS : snapshot;

  // Loop through each of the last `N_HISTORY_SNAPS` recorded stellar mass
  // bursts and calculate the amount of energy and mass that they will release
  // in the current time step.
  for (int i_burst = 1; i_burst < n_bursts; i_burst++) {
#if USE_MINI_HALOS
    m_stars_II = gal->NewStars_II[i_burst];
    m_stars_III = gal->NewStars_III[i_burst];
#else
    m_stars_II = gal->NewStars[i_burst];
#endif
    if (cohort_feedback)
      m_stars_II = 0.0;
    double m_stars = m_stars_II + m_stars_III;

    // Only need to do this if any stars formed in this history bin
    if (m_stars > 1e-10) {
      if (!cohort_feedback) {
        double metallicity = calc_metallicity(m_stars, gal->NewMetals[i_burst]);
        m_recycled_II += m_stars_II * get_recycling_fraction(i_burst, metallicity);
        new_metals += m_stars_II * get_metal_yield(i_burst, metallicity);
        sn_energy_II += m_stars_II * get_SN_energy(i_burst, metallicity);
      }
#if USE_MINI_HALOS
      m_recycled_III += m_stars_III * CCSN_PopIII_Yield(i_burst, snapshot, 0) * MassSNII;
      new_metals += m_stars_III * CCSN_PopIII_Yield(i_burst, snapshot, 1) * MassSNII;
      m_remnant += m_stars_III * CCSN_PopIII_Yield(i_burst, snapshot, 2) * MassSNII;
      sn_energy_III +=
        get_SN_energy_PopIII(i_burst, snapshot, 0) * m_stars_III; // This is DeltaM reheat (eq.16 Mutch+16) * ENOVA
#endif
    }
  }

  if (sn_energy_II > 0.0)
    m_reheat_II = calc_sn_reheat_eff(gal, snapshot, 2) * sn_energy_II /
                  (cohort_feedback ? imf_reference_energy() : get_total_SN_energy());
  sn_energy_II *= calc_sn_ejection_eff(gal, snapshot, 2);
#if USE_MINI_HALOS
  if (cohort_feedback)
    gal->ImfBubbleEnergy += sn_energy_II * energy_unit / run_globals.params.Hubble_h;
  m_reheat_III = calc_sn_reheat_eff(gal, snapshot, 3) * sn_energy_III / ENOVA_CC;
  sn_energy_III *=
    (calc_sn_ejection_eff(gal, snapshot, 3) * NumberSNII * 1e10 / run_globals.params.Hubble_h / energy_unit);

  // Maybe for the SN ejection efficiency is more important to distinguish between PISN/CC rather than Pop.III/II
#endif
  m_recycled = m_recycled_II + m_recycled_III;
  m_reheat = m_reheat_II + m_reheat_III;
  sn_energy = sn_energy_II + sn_energy_III; // Convert from erg to internal units! 10^10Msol/h * (km/s)^2

  // We can only reheat as much gas as we have available.  Let's inforce this
  // now, to ensure that the maximal amount of available energy is used to
  // eject gas from the system.
  if (m_reheat > gal->ColdGas)
    m_reheat = gal->ColdGas;

  assert(m_reheat >= 0);
  assert(m_recycled >= 0);
  assert(new_metals >= 0);
#if USE_MINI_HALOS
  assert(m_reheat_III >= 0);
  assert(m_recycled_III >= 0);
  assert(m_reheat_II >= 0);
  assert(m_recycled_II >= 0);
  assert(m_remnant >= 0);
#endif

  // how much mass is ejected due to this star formation episode?
  if (!gal->ghost_flag)
    fof_Vvir = gal->Halo->FOFGroup->Vvir;
  else
    fof_Vvir = -1;

  m_eject = calc_ejected_mass(&m_reheat, sn_energy, gal->Vvir, fof_Vvir);

  // Note that m_eject returned for ghosts by calc_ejected_mass() is
  // meaningless in the current physical prescriptions.  This fact is dealt
  // with in update_reservoirs_from_sn_feedback().

  assert(m_reheat >= 0);
  assert(m_eject >= 0);
#if USE_MINI_HALOS
  assert(m_reheat_III >= 0);
  assert(m_reheat_II >= 0);
#endif

  // update the baryonic reservoirs
  update_sn_reservoirs(gal,
                       m_reheat,
                       m_eject,
                       m_recycled,
                       m_recycled_III,
                       m_recycled_II,
                       m_remnant,
                       new_metals,
                       new_metals - pop2_gross_metals + birth_metals);
}

static void feedback_at_birth(galaxy_t* gal,
                              double* m_stars,
                              int snapshot,
                              int birth_snapshot,
                              double* m_reheat,
                              double* m_eject,
                              double* m_recycled,
                              double* m_remnant,
                              double* new_metals)
{
  bool Flag_IRA = (bool)(run_globals.params.physics.Flag_IRA);
  double sn_energy = 0.0;
#if USE_MINI_HALOS
  double energy_unit = run_globals.units.UnitEnergy_in_cgs;
  double MassPISN = run_globals.MassPISN;
  double MassSNII = run_globals.MassSNII;
  double MassBHs = run_globals.MassBHs;
#endif

  // init (just in case!)
  *m_reheat = *m_recycled = *new_metals = *m_eject = *m_remnant = 0.0;

  // Here we approximate a constant SFR accross the timestep by a single burst
  // at t=0.5*dt. This is a pretty good approximation (to within ~15% of the
  // true number of SN that would have gone of by the end of the timestep for a
  // constant SFR). SN feedback due to merger driven starbursts adopts the same
  // approximation.

  // At this point, the baryonic reservoirs have not been updated. Thus, use the metallicity
  // of cold gas for new formed stars.
  double metallicity = calc_metallicity(gal->ColdGas, gal->MetalsColdGas);
  bool cohort_feedback = run_globals.params.physics.Flag_IMF_transition && imf_is_pop2(gal);
  if (cohort_feedback) {
    double birth_metals;
    imf_feedback_new(
      *m_stars, metallicity, birth_snapshot, snapshot, m_recycled, new_metals, &birth_metals, &sn_energy);
  } else if (!Flag_IRA) {
    // Calculate recycled mass and metals by yield tables
    // Total yield includes H and He and all other elements
    // Total metal yield includes all elements except H and He
#if USE_MINI_HALOS
    if (gal->Galaxy_Population == 2) {
#endif
      *m_recycled = *m_stars * get_recycling_fraction(0, metallicity);
      *new_metals = *m_stars * get_metal_yield(0, metallicity);
#if USE_MINI_HALOS
    } else if (gal->Galaxy_Population == 3) {
      *m_recycled = *m_stars * (CCSN_PopIII_Yield(0, snapshot, 0)) * MassSNII;
      *new_metals = *m_stars * CCSN_PopIII_Yield(0, snapshot, 1) * MassSNII;
      *m_remnant = *m_stars * (MassBHs + CCSN_PopIII_Yield(0, snapshot, 2) * MassSNII);
      if (MassPISN > 0) { // Account for PISN
        *m_recycled += *m_stars * PISN_PopIII_Yield(0) * MassPISN;
        if (*m_stars * PISN_PopIII_Yield(1) * MassPISN - (20.0 / 1e10 * run_globals.params.Hubble_h) > 0.0)
          *new_metals += *m_stars * PISN_PopIII_Yield(1) * MassPISN - (20.0 / 1e10 * run_globals.params.Hubble_h);
      }
    }
#endif
  } else {
    // Recycling fraction and metals yield are input parameters when using IRA
#if USE_MINI_HALOS
    if (gal->Galaxy_Population == 2) {
#endif
      *m_recycled = *m_stars * run_globals.params.physics.SfRecycleFraction;
      *new_metals = *m_stars * run_globals.params.physics.Yield;
#if USE_MINI_HALOS
    } else if (gal->Galaxy_Population == 3) {
      *m_recycled = *m_stars * run_globals.params.physics.SfRecycleFraction_III;
      *new_metals = *m_stars * run_globals.params.physics.Yield_III;
    }
#endif
  }

#if USE_MINI_HALOS
  if (gal->Galaxy_Population == 2) {
#endif
    // calculate the SNII energy and total reheated mass
    if (!cohort_feedback)
      sn_energy = *m_stars * get_SN_energy(0, metallicity);
    if (sn_energy > 0.0)
      *m_reheat = calc_sn_reheat_eff(gal, snapshot, 2) * sn_energy /
                  (cohort_feedback ? imf_reference_energy() : get_total_SN_energy());
    sn_energy *= calc_sn_ejection_eff(gal, snapshot, 2);
#if USE_MINI_HALOS
  } else if (gal->Galaxy_Population == 3) {
    sn_energy = (*m_stars) * (get_SN_energy_PopIII(0, snapshot, 0) + get_SN_energy_PopIII(0, snapshot, 1)); // erg
    sn_energy /= energy_unit; // Convert this because you need in internal units it for m_ejected
    *m_reheat = calc_sn_reheat_eff(gal, snapshot, 3) * (*m_stars) *
                (get_SN_energy_PopIII(0, snapshot, 1) / ENOVA_PISN + get_SN_energy_PopIII(0, snapshot, 0) / ENOVA_CC);
    sn_energy *= calc_sn_ejection_eff(gal, snapshot, 3);
  }
#endif

  // We can only reheat as much gas as we have available.  Let's inforce this
  // now, to ensure that the maximal amount of available energy is used to
  // eject gas from the system.
  if (*m_reheat > gal->ColdGas)
    *m_reheat = gal->ColdGas;

  // attenuate the star formation if necessary, so that we are being consistent
  // if (*m_reheat + *m_stars - *m_recycled > gal->ColdGas)
  if (*m_reheat + *m_stars > gal->ColdGas) {
    double frac = gal->ColdGas / (*m_reheat + *m_stars);

    *m_reheat *= frac;
    *m_stars *= frac;
    *m_recycled *= frac;
    *m_remnant *= frac;
    if (cohort_feedback) {
      *new_metals *= frac;
      sn_energy *= frac;
    }
  }
#if USE_MINI_HALOS
  if (cohort_feedback)
    gal->ImfBubbleEnergy += sn_energy * energy_unit / run_globals.params.Hubble_h;
#endif
  CLAMP_NEGATIVE(*new_metals); // Just to be sure
  assert(*m_recycled >= 0);
  assert(*m_reheat >= 0);
  assert(*m_remnant >= 0);

  // how much mass is ejected due to this star formation episode? (ala Croton+ 2006)
  *m_eject = calc_ejected_mass(m_reheat, sn_energy, gal->Vvir, gal->Halo->FOFGroup->Vvir);

  assert(*m_reheat >= 0);
  assert(*m_eject >= 0);
}

void contemporaneous_supernova_feedback(galaxy_t* gal,
                                        double* mass,
                                        int snapshot,
                                        double* reheat,
                                        double* eject,
                                        double* recycled,
                                        double* remnant,
                                        double* metals)
{
  feedback_at_birth(gal, mass, snapshot, snapshot, reheat, eject, recycled, remnant, metals);
}

double form_stars_with_feedback(galaxy_t* gal, double mass, int snapshot, SFtype type)
{
  double reheat, eject, recycled, remnant, metals;
  bool pop2 = imf_is_pop2(gal);
  bool cohort_feedback = pop2 && run_globals.params.physics.Flag_IMF_transition;
  int birth_snapshot = (cohort_feedback && type == INSITU) ? imf_insitu_birth_snapshot(gal, snapshot) : snapshot;
  double birth_z = calc_metallicity(gal->ColdGas, gal->MetalsColdGas);
  feedback_at_birth(gal, &mass, snapshot, birth_snapshot, &reheat, &eject, &recycled, &remnant, &metals);
  update_reservoirs_from_sf(gal, mass, snapshot, type);
  update_sn_reservoirs(gal,
                       reheat,
                       eject,
                       recycled,
                       pop2 ? 0.0 : recycled,
                       pop2 ? recycled : 0.0,
                       remnant,
                       metals,
                       cohort_feedback ? birth_z * recycled : metals);
  return mass;
}

#if USE_MINI_HALOS
void calc_metal_bubble(galaxy_t* gal, int snapshot) // result in internal units (Mpc/h) This new function assumes that a
                                                    // bubble will overtake a previous one in no more than 17 snapshots!
{
  int n_bursts = (snapshot >= N_HISTORY_SNAPS) ? N_HISTORY_SNAPS : snapshot;

  double UnitMass_in_g = run_globals.units.UnitMass_in_g;
  double UnitLength_in_cm = run_globals.units.UnitLength_in_cm;
  double energy_unit = run_globals.units.UnitEnergy_in_cgs;
  double time_unit = run_globals.units.UnitTime_in_s;

  double sn_energy = 0.0;

  double gas_density; // Of the halo, we need this when the metal bubble is within the virial radius
  double IGM_density; // Once the bubble escapes the virial radius of the galaxy we need to use this one

  int MetalGridDim = run_globals.params.MetalGridDim;
  double box_size = run_globals.params.BoxSize;
  double pixel_length_metals = box_size / (double)MetalGridDim; // (cMpc/h)

  gas_density = (gal->ColdGas + gal->HotGas) * UnitMass_in_g / PROTONMASS /
                (4.0 * M_PI / 3.0 * pow(gal->Rvir * UnitLength_in_cm, 3.)); // cm^-3
  IGM_density = gal->Gas_IGM * UnitMass_in_g / PROTONMASS *
                pow(pixel_length_metals / (1.0 + run_globals.ZZ[snapshot]) * UnitLength_in_cm, -3.);
  // First evolve the existing RmetalBubble (you do this also for the ghost galaxies).

  if (gal->RmetalBubble > 0.) {
    if ((gal->RmetalBubble <= gal->Rvir) && (gas_density >= IGM_density))
      gal->RmetalBubble = gal->PrefactorBubble * pow(gas_density, -0.2) *
                          pow((gal->TimeBubble - run_globals.LTTime[snapshot] * time_unit), 0.4);
    else
      gal->RmetalBubble = gal->PrefactorBubble * pow(IGM_density, -0.2) *
                          pow((gal->TimeBubble - run_globals.LTTime[snapshot] * time_unit), 0.4);
  }

  bool cohort_feedback = run_globals.params.physics.Flag_IMF_transition != 0;
  if (gal->Type == 0) {
    if (cohort_feedback)
      sn_energy = gal->ImfBubbleEnergy;
    for (int i_burst = 0; i_burst < n_bursts; i_burst++) {
      double m_stars_II = gal->NewStars_II[i_burst];
      double m_stars_III = gal->NewStars_III[i_burst];
      double m_stars = m_stars_II + m_stars_III;

      // Compute the SN energy that drives the metal bubble.
      if (!cohort_feedback && m_stars_II > 1e-10) {
        double metallicity = calc_metallicity(m_stars, gal->NewMetals[i_burst]);
        sn_energy += m_stars_II * get_SN_energy(0, metallicity) * energy_unit * calc_sn_ejection_eff(gal, snapshot, 2);
      } else if (m_stars_III > 1e-10) {
        if (i_burst == 0) // You have both CC and PISN
          sn_energy += (get_SN_energy_PopIII(i_burst, snapshot, 0) + get_SN_energy_PopIII(i_burst, snapshot, 1)) *
                       m_stars_III * calc_sn_ejection_eff(gal, snapshot, 3);
        else
          sn_energy +=
            get_SN_energy_PopIII(i_burst, snapshot, 0) * m_stars_III * calc_sn_ejection_eff(gal, snapshot, 3);
      }
      if (i_burst != 0) {
        gal->Prefactor[n_bursts - i_burst] = gal->Prefactor[n_bursts - i_burst - 1];
        gal->Times[n_bursts - i_burst] = gal->Times[n_bursts - i_burst - 1];
        if (gal->Prefactor[n_bursts - i_burst] > 0.0) {
          if ((gal->Radii[n_bursts - i_burst] >= gal->Rvir) || (IGM_density >= gas_density))
            gal->Radii[n_bursts - i_burst] =
              gal->Prefactor[n_bursts - i_burst] * pow(IGM_density, -0.2) *
              pow((gal->Times[n_bursts - i_burst] - run_globals.LTTime[snapshot] * time_unit), 0.4);
          else
            gal->Radii[n_bursts - i_burst] =
              gal->Prefactor[n_bursts - i_burst] * pow(gas_density, -0.2) *
              pow((gal->Times[n_bursts - i_burst] - run_globals.LTTime[snapshot] * time_unit), 0.4);
        } else
          gal->Radii[n_bursts - i_burst] = 0.0;
        if (gal->Radii[n_bursts - i_burst] > gal->RmetalBubble) {
          // Look if one of the new bubbles is bigger than RmetalBubble
          // and in this case this will be the new metal bubble associated to the galaxy.
          gal->RmetalBubble = gal->Radii[n_bursts - i_burst];
          gal->PrefactorBubble = gal->Prefactor[n_bursts - i_burst];
          gal->TimeBubble = gal->Times[n_bursts - i_burst];
        }
      }
    }
  }
  gal->ImfBubbleEnergy = 0.0;
  if (!gal->ghost_flag) {
    gal->Prefactor[0] = pow(sn_energy / PROTONMASS, 0.2) / UnitLength_in_cm; // Mpc s^-0.4
    gal->Times[0] = run_globals.LTTime[snapshot] * time_unit;                // s
  } else {
    gal->Prefactor[0] = 0.0;
    gal->Times[0] = 0.0;
  }
  gal->Radii[0] = 0.0;
}
#endif
