"""Physical constants and labelled assumptions used by the energy features.

Every value says where it comes from. ASSUMPTION marks a value without an official source;
it is used only where unavoidable and its effect is documented in data/README.md.
"""

from __future__ import annotations

# Stoichiometric air-fuel ratio for E10 fuel: Oh, LeBlanc and Peng, "Vehicle Energy Dataset
# (VED)", IEEE T-ITS 2020 (arXiv:1905.02081), Section II-C.
AFR_E10 = 14.08

# Air density at sea level, U.S. Standard Atmosphere 1976 (15 degC): used only in the paper's
# third fuel method (absolute load and RPM, Algorithm 1) for trips without MAF or Fuel Rate.
AIR_DENSITY_KG_M3 = 1.225

# ASSUMPTION: density of E10 gasoline. No official source was found; non-official references
# give 0.73 to 0.76 kg/L. Used only to turn the Fuel Rate signal (L/h, 1,351 PHEV trips) into
# mass and to show L/100 km; fuel mass from MAF does not depend on it.
FUEL_DENSITY_KG_L = 0.745
FUEL_DENSITY_RANGE_KG_L = (0.73, 0.76)

# Exact definition of the avoirdupois pound.
LB_TO_KG = 0.45359237

# Energy content (lower heating value) of gasoline/E10, U.S. DOE Alternative Fuels Data Center,
# Fuel Properties Comparison (from Argonne GREET 2019): 112,114 to 116,090 Btu per gallon; and
# 3,414 Btu per kWh for electricity. Used in step 6.5.
E10_LHV_BTU_PER_GAL = (112_114, 116_090)
BTU_PER_KWH = 3_414
LITERS_PER_GALLON = 3.785411784  # exact U.S. gallon
